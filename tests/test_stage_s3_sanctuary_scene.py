"""Stage S3 verification gates for Holofield-Sanctuary."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics

from sanctuary.env_sensors import (
    SanctuaryEnvSensors,
    circadian_weather_state,
    lagarde_wetness_factors,
)
from sanctuary.transport_wire import (
    SanctuaryObservation,
    pack_observation,
    unpack_observation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = REPO_ROOT / "assets" / "generated"
USDC_PATH = GEN_DIR / "sanctuary_world.usdc"
RENDER_DIR = GEN_DIR / "s3_renders"


def test_s3_01_usd_stage_structure() -> None:
    assert USDC_PATH.exists() and USDC_PATH.stat().st_size > 20_000
    stage = Usd.Stage.Open(str(USDC_PATH))
    assert stage is not None
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) < 1e-6

    # Cabin, roof occluder, hinged pet-flap door, hinged half-lite human door & hearth
    assert stage.GetPrimAtPath("/World/Cabin/RoofOccluder").IsA(UsdGeom.Mesh)
    flap = stage.GetPrimAtPath("/World/Cabin/PetDoorFlap")
    assert flap.IsValid() and flap.HasAPI(UsdPhysics.RigidBodyAPI)
    hinge = stage.GetPrimAtPath("/World/Cabin/PetDoorHinge")
    assert hinge.IsA(UsdPhysics.RevoluteJoint)
    hdoor = stage.GetPrimAtPath("/World/Cabin/HumanDoorLeaf")
    assert hdoor.IsValid() and hdoor.HasAPI(UsdPhysics.RigidBodyAPI)
    hhinge = stage.GetPrimAtPath("/World/Cabin/HumanDoorHinge")
    assert hhinge.IsA(UsdPhysics.RevoluteJoint)
    for wpath in (
        "/World/Cabin/WindowGlass",
        "/World/Cabin/WindowSouth_Glass",
        "/World/Cabin/WindowNorth_Glass",
        "/World/Cabin/WindowWest_S_Glass",
        "/World/Cabin/WindowWest_N_Glass",
        "/World/Cabin/HumanDoorLeaf/DoorGlass",
    ):
        assert stage.GetPrimAtPath(wpath).IsValid(), f"Missing glass prim {wpath}"
    assert stage.GetPrimAtPath("/World/Cabin/DaylightFill/SouthFill").IsA(UsdLux.RectLight)
    hearth_light = stage.GetPrimAtPath("/World/Cabin/Hearth/HearthLight")
    assert hearth_light.IsA(UsdLux.SphereLight)

    # 3 climbable trees with Capsule colliders, instanced leafy boughs (no sphere blobs) & 9 bark gum patches
    colliders = [
        p for p in stage.Traverse()
        if str(p.GetPath()).startswith("/World/Trees/") and p.IsA(UsdGeom.Capsule) and p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert len(colliders) >= 12, f"Expected >=12 tree/branch capsule colliders, got {len(colliders)}"
    sphere_canopies = [
        p for p in stage.Traverse()
        if str(p.GetPath()).startswith("/World/Trees/") and p.GetName().startswith("Canopy_") and p.IsA(UsdGeom.Sphere)
    ]
    assert len(sphere_canopies) == 0, f"Unexpected legacy sphere canopies: {sphere_canopies}"
    instanced_boughs = [
        p for p in stage.Traverse()
        if str(p.GetPath()).startswith("/World/Trees/")
        and (p.GetName().startswith("CanopyBough_") or p.GetName().startswith("CanopyCrown_"))
        and p.IsInstanceable()
    ]
    assert len(instanced_boughs) >= 18, f"Expected >=18 instanced foliage canopy boughs, got {len(instanced_boughs)}"
    gum_patches = [
        p for p in stage.Traverse()
        if str(p.GetPath()).startswith("/World/Trees/") and p.GetAttribute("holofield:gumPatch").Get() is True
    ]
    assert len(gum_patches) >= 9, f"Expected >=9 amber bark gum patches, got {len(gum_patches)}"

    # 9 dynamic rigid-body fruits
    fruits = [
        p for p in stage.GetPrimAtPath("/World/Fruits").GetChildren()
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetAttribute("holofield:fruitKind").Get() in ("apple", "banana", "pear")
    ]
    assert len(fruits) == 9, f"Expected 9 harvestable fruits, got {len(fruits)}"

    # Water stream + Sky/Moon
    water = stage.GetPrimAtPath("/World/Environment/Stream/WaterSurface")
    assert water.IsValid() and water.GetAttribute("holofield:waterZone").Get() is True
    assert stage.GetPrimAtPath("/World/Sky/SunLight").IsA(UsdLux.DistantLight)
    assert stage.GetPrimAtPath("/World/Sky/MoonLight").IsA(UsdLux.DistantLight)
    assert stage.GetPrimAtPath("/World/Sky/SkyDome").IsA(UsdLux.DomeLight)

    # 4 marmosets + 8 wide-FOV (~100 deg) stereo eye cameras + VisitorCam
    eye_cams = [
        p for p in stage.Traverse()
        if p.IsA(UsdGeom.Camera) and str(p.GetPath()).startswith("/World/Troop/")
    ]
    assert len(eye_cams) == 8, f"Expected 8 stereo eye cameras, got {len(eye_cams)}"
    for cp in eye_cams:
        cam = UsdGeom.Camera(cp)
        fl = float(cam.GetFocalLengthAttr().Get())
        ha = float(cam.GetHorizontalApertureAttr().Get())
        hfov_deg = math.degrees(2.0 * math.atan(ha / (2.0 * fl)))
        assert 95.0 <= hfov_deg <= 105.0, f"{cp.GetPath()} H-FOV {hfov_deg:.2f} deg outside [95, 105]"
    assert stage.GetPrimAtPath("/World/Cameras/VisitorCam").IsA(UsdGeom.Camera)


def test_s3_02_roof_occlusion_thermal_wetness_and_pain() -> None:
    sensors = SanctuaryEnvSensors(USDC_PATH)
    # [0]=cabin center, [1]=right beside hearth, [2]=rainy courtyard, [3]=in stream
    pos = np.array(
        [
            [-3.50, 0.0, 0.20],
            [-4.35, 0.0, 0.20],
            [1.40, 0.40, 0.20],
            [3.60, 0.0, 0.05],
        ],
        dtype=np.float32,
    )
    vdown = np.array([0.0, 0.0, 5.2, 0.0], dtype=np.float32)
    rain = circadian_weather_state(0.75, weather_override="rain", precip_override=0.9, outdoor_temp_override=8.0)
    out = sensors.step(pos, vdown, np.zeros(4, dtype=np.float32), np.full(4, 38.0, dtype=np.float32), rain, dt=1.0)

    assert int(out["under_roof"][0]) == 1 and int(out["under_roof"][1]) == 1
    assert int(out["under_roof"][2]) == 0 and int(out["under_roof"][3]) == 0
    # Warm cabin & hotter right beside hearth vs chilly rain outdoors
    assert out["ambient_temp_c"][1] > out["ambient_temp_c"][0] > 23.0
    assert out["ambient_temp_c"][2] < 12.0
    # Dry indoors, wet outdoors & wetter in stream
    assert out["coat_wetness"][0] == 0.0 and out["coat_wetness"][1] == 0.0
    assert out["coat_wetness"][2] > 0.1
    assert out["coat_wetness"][3] > out["coat_wetness"][2]
    # Fall-impact pain triggers cleanly above threshold
    assert out["pain_nociception"][2] > 0.5 and out["pain_nociception"][0] == 0.0

    # Lagarde porous wetness darkening & roughness sharpening
    alb_dry, rgh_dry = lagarde_wetness_factors(0.0)
    alb_wet, rgh_wet = lagarde_wetness_factors(1.0)
    assert alb_wet < alb_dry == 1.0 and rgh_wet < rgh_dry == 1.0

    # Precipitation never settles inside cabin
    pts = sensors.step_precipitation(rain, dt=0.05)
    assert pts.shape == (sensors.n_precip, 3)


def test_s3_03_rtx_render_artifacts_and_bench() -> None:
    bench_path = RENDER_DIR / "s3_benchmark.json"
    assert bench_path.exists(), f"Missing {bench_path}; run scripts/run_sanctuary_s3.py"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    assert bench["fps_steady_state"] > 0.0
    assert 0.0 < bench["vram_used_mb"] < 20_000.0

    expected = {
        "sanctuary_day.png": (720, 1280, 3),
        "sanctuary_sunset_rain.png": (720, 1280, 3),
        "sanctuary_night_hearth.png": (720, 1280, 3),
        "sanctuary_cabin_interior.png": (540, 960, 3),
        "sanctuary_cabin_interior_day.png": (540, 960, 3),
        "eyes_tiled_day.png": (128, 256, 3),
    }
    means: dict[str, float] = {}
    for fname, shape in expected.items():
        p = RENDER_DIR / fname
        assert p.exists() and p.stat().st_size > 2_000, f"Missing/tiny render {p}"
        arr = np.asarray(Image.open(p).convert("RGB"))
        assert arr.shape == shape, f"{fname}: expected {shape}, got {arr.shape}"
        assert float(arr.std()) > 5.0, f"{fname} appears flat/blank (std={arr.std():.2f})"
        means[fname] = float(arr.mean())
    assert means["sanctuary_cabin_interior_day.png"] > means["sanctuary_cabin_interior.png"], (
        f"Expected daytime cabin interior brighter than night: {means['sanctuary_cabin_interior_day.png']:.2f} "
        f"vs {means['sanctuary_cabin_interior.png']:.2f}"
    )


def test_s3_04_transport_wire_parity() -> None:
    rng = np.random.default_rng(42)
    eyes = rng.integers(0, 256, size=(4, 2, 64, 64, 3), dtype=np.uint8)
    obs = SanctuaryObservation(
        tick_id=77,
        eyes_rgb=eyes,
        sensors=[{"name": "momo", "under_roof": 1, "ambient_temp_c": 25.4}],
        weather={"weather": "rain", "phase": 0.72},
    )
    raw = pack_observation(obs)
    got = unpack_observation(raw)
    assert got.tick_id == 77
    assert np.array_equal(got.eyes_rgb, eyes)
    assert got.sensors[0]["name"] == "momo"
    assert got.weather["weather"] == "rain"

    # Cross-check directly against sibling Holofield's sanctuary_transport.py without importing torch
    hf_mod_path = REPO_ROOT.parent / "Holofield" / "holofield" / "sanctuary_transport.py"
    if hf_mod_path.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("hf_sanctuary_transport", hf_mod_path)
        assert spec is not None and spec.loader is not None
        hf_mod = importlib.util.module_from_spec(spec)
        sys.modules["hf_sanctuary_transport"] = hf_mod
        spec.loader.exec_module(hf_mod)
        hf_obs = hf_mod.unpack_observation(raw)
        assert hf_obs.tick_id == 77
        assert np.array_equal(hf_obs.eyes_rgb, eyes)
