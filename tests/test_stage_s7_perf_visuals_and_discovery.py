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
"""Regression tests for Stage S7: Wave 1 performance, Wave 2 visuals & Waves 3-4 discovery physics."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade

from sanctuary.env_sensors import SanctuaryEnvSensors, circadian_weather_state
from sanctuary.isaac_runtime import _EXPR_CACHE
from sanctuary.portal_server import PortalBridge, _PortalHTTPHandler
from sanctuary.primate_motor import BehaviorState, PrimateMotorController
from sanctuary.usd_skel_driver import UsdSkelTroopDriver

REPO_ROOT = Path(__file__).resolve().parent.parent
USDC_PATH = REPO_ROOT / "assets" / "generated" / "sanctuary_world.usdc"
TEX_DIR = REPO_ROOT / "assets" / "generated" / "textures"


def test_s7_01_wave1_perf_optimizations_and_portal_controls() -> None:
    # _EXPR_CACHE exists for dirty-gated blendshape writes
    assert isinstance(_EXPR_CACHE, dict)

    # PrimateMotorController.step_state_only returns BehaviorState cleanly
    ctrl = PrimateMotorController()
    beh = ctrl.step_state_only(fwd_speed=0.25, dt=0.06)
    assert isinstance(beh, BehaviorState)
    assert beh == BehaviorState.QUADRUPED_WALK
    beh_run = ctrl.step_state_only(fwd_speed=0.45, dt=0.06)
    assert beh_run == BehaviorState.BOUND_GALLOP
    beh_eat = ctrl.step_state_only(fwd_speed=0.0, eating=True, dt=0.06)
    assert beh_eat == BehaviorState.FORAGE_EAT

    # SanctuaryEnvSensors defaults to CPU to avoid contending with RTX for N=4
    sensors = SanctuaryEnvSensors(USDC_PATH)
    assert sensors.device == "cpu"

    # Portal HTTP/1.1 keep-alive + discovery controls
    assert _PortalHTTPHandler.protocol_version == "HTTP/1.1"
    bridge = PortalBridge()
    assert bridge.instinct_assist == 1.0
    bridge.apply_control({
        "instinct_assist": 0.0,
        "avatar_interact": True,
        "avatar_call_cue": True,
    })
    assert bridge.instinct_assist == 0.0
    av = bridge.consume_avatar_input()
    assert av["interact"] is True
    assert av["call_cue"] is True
    av2 = bridge.consume_avatar_input()
    assert av2["interact"] is False
    assert av2["call_cue"] is False


def test_s7_02_wave2_textures_and_stage_visual_upgrades() -> None:
    with Image.open(TEX_DIR / "terrain_composite_diff.jpg") as im:
        assert im.size == (4096, 4096)
    with Image.open(TEX_DIR / "bark_moss_diff.jpg") as im:
        assert im.size == (2048, 2048)
    assert (TEX_DIR / "hearth_rug_nor.jpg").exists()
    assert (TEX_DIR / "hearth_rug_rough.jpg").exists()
    assert (TEX_DIR / "cushion_linen_diff.jpg").exists()
    assert (TEX_DIR / "polypore_fungi_diff.jpg").exists()
    assert (TEX_DIR / "firebox_soot_diff.jpg").exists()

    stage = Usd.Stage.Open(str(USDC_PATH))
    assert stage is not None

    # Thin-walled OmniGlass water surface
    water_prim = stage.GetPrimAtPath("/World/Environment/Stream/WaterSurface")
    assert water_prim.IsValid()
    mat, _ = UsdShade.MaterialBindingAPI(water_prim).ComputeBoundMaterial()
    assert mat.GetPrim().IsValid()
    found_thin_walled = False
    for child in mat.GetPrim().GetChildren():
        sh = UsdShade.Shader(child)
        tw = sh.GetInput("thin_walled")
        if tw and tw.Get() is True:
            found_thin_walled = True
    assert found_thin_walled, "Expected WaterSurface OmniGlass thin_walled=True"

    # PointInstancers for cobbles and groundcover
    cobbles = stage.GetPrimAtPath("/World/Environment/Stream/RiverCobbles")
    assert cobbles.IsValid() and cobbles.IsA(UsdGeom.PointInstancer)
    gc = stage.GetPrimAtPath("/World/Environment/GroundcoverInstancer")
    assert gc.IsValid() and gc.IsA(UsdGeom.PointInstancer)

    # Exterior & interior hero upgrades
    assert stage.GetPrimAtPath("/World/Cabin/PorchRoof").IsValid()
    assert stage.GetPrimAtPath("/World/Cabin/NestCushion").IsValid()
    for i in range(6):
        assert stage.GetPrimAtPath(f"/World/Props/Fungi_{i}").IsValid()

    # Discovery prop prims
    for p in (
        "/World/Discovery/NutPod_0",
        "/World/Discovery/NutPod_1",
        "/World/Discovery/NutPod_2",
        "/World/Discovery/BirchFootlog",
        "/World/Discovery/PuzzleBoxHinged",
        "/World/Discovery/PuzzleBoxSlider",
        "/World/Discovery/PulleyBasket",
        "/World/Discovery/StepBlock_0",
        "/World/Discovery/StepBlock_1",
        "/World/Discovery/RollLog_0",
        "/World/Discovery/SeesawPlank",
        "/World/Discovery/CoopFeeder",
    ):
        assert stage.GetPrimAtPath(p).IsValid(), f"Missing discovery prim: {p}"


def test_s7_03_discovery_pet_door_and_nut_cracking() -> None:
    stage = Usd.Stage.Open(str(USDC_PATH))
    driver = UsdSkelTroopDriver(stage, instinct_assist=0.0)
    disc = driver.discovery

    # Closed pet door blocks crossing in discovery mode
    momo = driver.agents["momo"]
    momo.x, momo.y, momo.z = -1.25, 0.0, 0.08
    momo.yaw_rad = math.radians(90.0)  # facing -X into cabin
    for _ in range(10):
        driver.step_agent(
            "momo", fwd=0.6, strafe=0.0, body_dyaw=0.0,
            head_yaw=0.0, head_pitch=0.0, vergence_rad=0.03, dt=0.06,
        )
    assert not disc.is_pet_door_passable()
    assert momo.x > -1.50, "Closed pet flap must block passive walk-through when instinct_assist=0"

    # Sustained pushing opens flap past 38 deg, lets Momo cross inside, then swings shut behind her!
    max_open_deg = 0.0
    ever_passable = False
    for _ in range(30):
        driver.step_agent(
            "momo", fwd=0.8, strafe=0.0, body_dyaw=0.0,
            head_yaw=0.0, head_pitch=0.0, vergence_rad=0.03, interact=1.0, dt=0.06,
        )
        driver.step_world_props(dt=0.06)
        max_open_deg = max(max_open_deg, abs(disc.pet_door_deg))
        ever_passable = ever_passable or disc.is_pet_door_passable()
    assert max_open_deg >= 38.0
    assert ever_passable is True
    assert momo.x < -1.65, "Momo should cross cleanly inside once pet flap opens past 38 deg"

    # NutPod cracks open when dropped >= 0.30 m and rewards eating
    nut = disc.nuts[0]
    assert not nut.cracked
    nut.z = nut.z + 0.55
    nut.peak_z_air = nut.z
    nut.vz = -0.5
    nut.grounded = False
    for _ in range(30):
        driver.step_world_props(dt=0.05)
    assert nut.cracked is True

    prev_fruits = momo.fruits_eaten
    momo.x, momo.y, momo.z = nut.x, nut.y, nut.z - nut.radius
    driver._last_agent_inputs["momo"] = {"interact": -0.8}
    driver.step_world_props(dt=0.06)
    assert nut.eaten is True
    assert momo.fruits_eaten == prev_fruits + 1


def test_s7_04_footlog_puzzles_pulley_blocks_seesaw() -> None:
    stage = Usd.Stage.Open(str(USDC_PATH))
    driver = UsdSkelTroopDriver(stage, instinct_assist=0.0)
    disc = driver.discovery
    momo = driver.agents["momo"]

    # BirchFootlog rocks under off-center load and splashes past 22 deg
    momo.x = disc.footlog_x
    momo.y = disc.footlog_y + disc.footlog_half_w * 0.9
    momo.z = 0.085
    splashed = False
    for _ in range(45):
        out = disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={})
        if out["momo"]["splash"]:
            splashed = True
    assert abs(disc.footlog_roll_deg) > 10.0
    assert splashed is True

    # PuzzleBoxHinged lifts past 75 deg and rewards
    hx, hy, hz = disc.hinged_box_pos
    momo.x, momo.y, momo.z = hx, hy, hz
    for _ in range(40):
        disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={"momo": {"interact": 1.0}})
    assert disc.hinged_lid_deg >= 75.0
    disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={"momo": {"interact": -0.6}})
    assert disc.hinged_reward_available is False

    # PuzzleBoxSlider slides open and rewards
    sx, sy, sz = disc.slider_box_pos
    momo.x, momo.y, momo.z = sx, sy, sz
    for _ in range(20):
        disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={"momo": {"interact": 1.0}})
    assert disc.slider_u >= 0.16
    disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={"momo": {"interact": -0.6}})
    assert disc.slider_reward_available is False

    # PulleyBasket lowers on pull and holds via 5 s ratchet pawl
    z0 = disc.pulley_basket_z
    tx, ty = disc.pulley_toggle_xy
    momo.x, momo.y, momo.z = tx, ty, 0.0
    for _ in range(15):
        disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={"momo": {"interact": -0.9}})
    z_low = disc.pulley_basket_z
    assert z_low < z0 - 0.3
    assert disc.pulley_ratchet_timer > 4.5
    disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={})
    assert abs(disc.pulley_basket_z - z_low) < 1e-4

    # Pushable StepBlock moves and elevates _ground_z
    blk = disc.blocks[1]
    bx0, by0 = blk.x, blk.y
    momo.x, momo.y, momo.z = bx0 - 0.25, by0, blk.z
    for _ in range(12):
        disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={"momo": {"interact": 1.0}})
    assert blk.x > bx0 + 0.1
    assert driver._ground_z(blk.x, blk.y) >= blk.z + blk.height - 1e-3

    # SeesawPlank tilts under off-center weight
    ssx, ssy, _ = disc.seesaw_pos
    momo.x, momo.y = ssx + 0.50, ssy
    for _ in range(25):
        disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={})
    assert disc.seesaw_deg > 5.0


def test_s7_05_coop_feeder_and_binaural_audio_and_nociception() -> None:
    stage = Usd.Stage.Open(str(USDC_PATH))
    driver = UsdSkelTroopDriver(stage, instinct_assist=0.0)
    disc = driver.discovery
    momo, pip = driver.agents["momo"], driver.agents["pip"]

    # Solo pull MUST NOT unlatch CoopFeeder
    momo.x, momo.y, momo.z = disc.coop_toggles[0][0], disc.coop_toggles[0][1], 0.0
    pip.x, pip.y = -4.0, 1.5
    for _ in range(25):
        disc.step(driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0, agent_inputs={"momo": {"interact": -1.0}})
    assert disc.coop_unlatched is False
    assert abs(disc.coop_bar_deg) > 1.0  # partial progress tilt feedback

    # Pair pull unlatches and rewards both after >= 0.8 s hold
    pip.x, pip.y, pip.z = disc.coop_toggles[1][0], disc.coop_toggles[1][1], 0.0
    m0, p0 = momo.fruits_eaten, pip.fruits_eaten
    for _ in range(20):
        disc.step(
            driver.agents, driver.caregiver, dt=0.06, instinct_assist=0.0,
            agent_inputs={"momo": {"interact": -1.0}, "pip": {"interact": -1.0}},
        )
    assert disc.coop_unlatched is True
    assert momo.fruits_eaten == m0 + 1
    assert pip.fruits_eaten == p0 + 1

    # Binaural audio panning & -8 dB cabin-wall attenuation
    disc.sound_events.clear()
    disc.emit_sound("troop_call", 2.0, 0.0, 0.2, amp=1.0, ttl=1.0)
    out_open = disc.compute_audio_ego(0.0, 0.0, 0.2, yaw_rad=0.0)
    assert out_open["troop_call"][1] > out_open["troop_call"][0], "Sound at +X should pan right when facing +Y"
    out_cab = disc.compute_audio_ego(-2.0, 0.0, 0.2, yaw_rad=0.0)
    assert out_cab["troop_call"][1] < out_open["troop_call"][1] * 0.55

    # Radiant hearth burn & sunlit thermal contrast
    sensors = SanctuaryEnvSensors(USDC_PATH)
    hx, hy, hz = sensors.hearth_pos
    w_clear = circadian_weather_state(0.50, weather_override="clear", precip_override=0.0, outdoor_temp_override=20.0)
    w_wind = circadian_weather_state(0.50, weather_override="rain", precip_override=0.5, outdoor_temp_override=20.0)
    pos = np.array([[hx + 0.45, hy, hz], [2.5, 0.0, 0.1]], dtype=np.float32)
    res_clear = sensors.step(pos, np.zeros(2, np.float32), np.zeros(2, np.float32), np.full(2, 38.0, np.float32), w_clear)
    res_rain = sensors.step(pos, np.zeros(2, np.float32), np.zeros(2, np.float32), np.full(2, 38.0, np.float32), w_wind)
    assert res_clear["pain_nociception"][0] > 0.5, "Hearth burn zone (d<0.72 m) must trigger pain"
    assert res_clear["ambient_temp_c"][1] > res_rain["ambient_temp_c"][1] + 2.0

    # Ballistic fall produces downward velocity on landing -> pain_nociception
    momo.x, momo.y, momo.z = 1.0, 1.0, 2.5
    momo.grounded = False
    momo.vz = -4.5
    driver.step_agent("momo", fwd=0.0, strafe=0.0, body_dyaw=0.0, head_yaw=0.0, head_pitch=0.0, vergence_rad=0.03, dt=0.06)
    max_vdown = 0.0
    for _ in range(20):
        driver.step_agent("momo", fwd=0.0, strafe=0.0, body_dyaw=0.0, head_yaw=0.0, head_pitch=0.0, vergence_rad=0.03, dt=0.06)
        max_vdown = max(max_vdown, max(0.0, -momo.vel_xyz[2]))
    assert max_vdown > 3.5

    # Brain client no longer leaks global weather booleans
    client_src = (REPO_ROOT / "scripts" / "run_sanctuary_s4_brain_client.py").read_text(encoding="utf-8")
    assert 'obs.weather.get("raining"' not in client_src
    assert 'obs.weather.get("snowing"' not in client_src


def test_s7_06_four_cabin_sleeping_beds() -> None:
    from sanctuary.scene_builder import CABIN_SLEEPING_BEDS

    assert len(CABIN_SLEEPING_BEDS) == 4
    stage = Usd.Stage.Open(str(USDC_PATH))
    assert stage is not None
    driver = UsdSkelTroopDriver(stage)

    # All 4 basket and cushion prims exist
    coords: list[tuple[float, float]] = []
    for bname, cname, bx, by, _byaw, _tint in CABIN_SLEEPING_BEDS:
        assert stage.GetPrimAtPath(f"/World/Cabin/{bname}").IsValid(), f"Missing {bname}"
        assert stage.GetPrimAtPath(f"/World/Cabin/{cname}").IsValid(), f"Missing {cname}"
        coords.append((bx, by))
        # Safe distance from hearth (-4.60, 0.0) burn zone (> 0.90 m)
        assert math.hypot(bx - (-4.60), by - 0.0) > 0.90, f"{bname} too close to hearth"
        # Cushion surface elevation
        assert driver._ground_z(bx, by) >= 0.13

    # Pairwise spacing >= 0.50 m
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            d = math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1])
            assert d >= 0.50, f"Beds {i} and {j} too close: {d:.3f} m"

    # At night, every one of the 4 beds puts a marmoset into sleeping=True
    momo = driver.agents["momo"]
    for _bname, _cname, bx, by, _byaw, _tint in CABIN_SLEEPING_BEDS:
        momo.x, momo.y, momo.z = bx, by, 0.135
        driver.step_agent(
            "momo", fwd=0.0, strafe=0.0, body_dyaw=0.0,
            head_yaw=0.0, head_pitch=0.0, vergence_rad=0.03,
            sun_elev=-0.25, dt=0.06,
        )
        assert momo.sleeping is True, f"Bed at ({bx}, {by}) should trigger sleeping=True at night"
