"""NVIDIA Isaac Sim 5.1 headless runtime for Holofield-Sanctuary (Stage S3).

Uses:
  - 1 `TiledRenderProduct` packing all 8 stereo eye cameras (4×2 × 64×64 = 256×128)
    with lossless uncompressed `uint8` RGB readback.
  - 1 `RenderProduct` (1280×720) for the Visitor / Spectator view.
  - Dynamic circadian sun/moon/HDRI lighting, hearth firelight flicker, Lagarde
    outdoor porous wetness shader modulation, and GPU Warp thermal/wetness/pain.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from sanctuary.transport_wire import (
    SanctuaryMotorPacket,
    SanctuaryObservation,
    ShmRingTransport,
    TcpSanctuaryServer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DL_DIR = REPO_ROOT / "assets" / "downloaded"
GEN_DIR = REPO_ROOT / "assets" / "generated"

TROOP_NAMES = ("momo", "pip", "kiki", "luna")
EYE_RES = 64
EXPRESSION_NAMES = ("expr_happy", "expr_sad", "expr_scared", "expr_mad", "expr_loving")


def apply_expression_weights(stage, prim_root: str, weights: Dict[str, float]) -> int:
    """Drive `UsdSkel.BlendShape` expression weights on any bound character meshes.

    Expects `neutral` as Basis and canonical shape-key names in `EXPRESSION_NAMES`.
    Safely no-ops on starter meshes that do not yet carry blendshapes.
    Returns the number of `UsdSkel` animation/binding prims updated.
    """
    from pxr import UsdSkel, Vt  # type: ignore[import-not-found]

    root = stage.GetPrimAtPath(prim_root)
    if not root.IsValid():
        return 0
    updated = 0
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(prim_root):
            continue
        if not prim.HasAPI(UsdSkel.BindingAPI):
            continue
        binding = UsdSkel.BindingAPI(prim)
        bs_attr = binding.GetBlendShapesAttr()
        bs_names = list(bs_attr.Get() or []) if bs_attr else []
        if not bs_names:
            continue
        # Ensure a matching SkelAnimation child or existing anim target stores weights
        anim_targets = binding.GetAnimationSourceRel().GetTargets()
        if not anim_targets:
            continue
        anim = UsdSkel.Animation(stage.GetPrimAtPath(anim_targets[0]))
        if not anim:
            continue
        vec = [float(max(0.0, min(1.0, weights.get(name, 0.0)))) for name in bs_names]
        anim.GetBlendShapesAttr().Set(Vt.TokenArray(bs_names))
        anim.GetBlendShapeWeightsAttr().Set(Vt.FloatArray(vec))
        updated += 1
    return updated


def _gpu_vram_used_mb() -> float:
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return -1.0


def run_s3(
    usdc_path: Path,
    *,
    snapshot_dir: Path | None = None,
    serve_shm: str | None = None,
    serve_tcp: str | None = None,
    max_ticks: int = 0,
) -> dict:
    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    shader_cache = REPO_ROOT / ".cache" / "isaac_shaders"
    shader_cache.mkdir(parents=True, exist_ok=True)
    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "anti_aliasing": 1,
            "multi_gpu": False,
        }
    )

    import carb.settings  # type: ignore[import-not-found]
    import omni.replicator.core as rep  # type: ignore[import-not-found]
    import omni.timeline  # type: ignore[import-not-found]
    import omni.usd  # type: ignore[import-not-found]
    from pxr import Gf, UsdGeom, UsdLux, UsdShade  # type: ignore[import-not-found]

    carb.settings.get_settings().set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)

    from sanctuary.env_sensors import (
        SanctuaryEnvSensors,
        WeatherSnapshot,
        circadian_weather_state,
        lagarde_wetness_factors,
    )

    t_boot = time.perf_counter()
    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(usdc_path))
    for _ in range(10):
        app.update()
    stage = usd_ctx.get_stage()

    # Bind Warp roof-occlusion, thermal, wetness & precipitation sensors
    sensors = SanctuaryEnvSensors(usdc_path)

    # Create 1 single-pass render_product_tiled packing all 8 stereo eyes (4×2 × 64×64 = 256×128)
    eye_cam_paths = [
        f"/World/Troop/{name}/eye_{side}_cam"
        for name in TROOP_NAMES
        for side in ("L", "R")
    ]
    used_tiled_api = "render_product_tiled"
    try:
        eyes_rp = rep.create.render_product_tiled(
            cameras=eye_cam_paths,
            tile_resolution=(EYE_RES, EYE_RES),
        )
        eyes_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        eyes_annot.attach([eyes_rp])
    except Exception as exc:
        print(f"[s3] render_product_tiled fallback note: {exc}")
        used_tiled_api = "individual_eye_fallback"
        eyes_rps = [rep.create.render_product(p, (EYE_RES, EYE_RES)) for p in eye_cam_paths]
        eyes_annots = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in eyes_rps]
        for a, rp in zip(eyes_annots, eyes_rps):
            a.attach([rp])
        eyes_rp = eyes_rps[0]
        eyes_annot = eyes_annots[0]

    # Create Visitor (1280×720) & Cabin Interior Hearth (960×540) cameras
    vis_rp = rep.create.render_product("/World/Cameras/VisitorCam", (1280, 720))
    vis_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    vis_annot.attach([vis_rp])

    cabin_rp = rep.create.render_product("/World/Cameras/CabinHearthCam", (960, 540))
    cabin_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    cabin_annot.attach([cabin_rp])

    # Pre-cache lighting, water ripple xform, porch lantern, precipitation & outdoor wettable prims
    sun_prim = stage.GetPrimAtPath("/World/Sky/SunLight")
    moon_prim = stage.GetPrimAtPath("/World/Sky/MoonLight")
    dome_prim = stage.GetPrimAtPath("/World/Sky/SkyDome")
    hearth_light = stage.GetPrimAtPath("/World/Cabin/Hearth/HearthLight")
    lantern_light = stage.GetPrimAtPath("/World/Cabin/PorchLantern/LanternLight")
    daylight_fills = [
        (stage.GetPrimAtPath("/World/Cabin/DaylightFill/SouthFill"), 4200.0),
        (stage.GetPrimAtPath("/World/Cabin/DaylightFill/NorthFill"), 3200.0),
        (stage.GetPrimAtPath("/World/Cabin/DaylightFill/EastFill"), 3000.0),
    ]
    water_xform_prim = stage.GetPrimAtPath("/World/Looks/StreamWater/TexTransform")
    precip_prim = stage.GetPrimAtPath("/World/Sky/PrecipPoints")
    wet_surfaces = []
    for prim in stage.Traverse():
        attr = prim.GetAttribute("holofield:wettable")
        if attr and attr.Get():
            pbr = stage.GetPrimAtPath(f"{prim.GetPath()}/PreviewSurface")
            if pbr.IsValid():
                wet_surfaces.append(UsdShade.Shader(pbr))

    hdris = {
        "day": str(DL_DIR / "hdris" / "epping_forest_01" / "epping_forest_01_2k.hdr"),
        "sunset": str(DL_DIR / "hdris" / "belfast_sunset_puresky" / "belfast_sunset_puresky_2k.hdr"),
        "night": str(DL_DIR / "celestial" / "nasa_starmap_2020_4k" / "starmap_2020_4k.exr"),
        "night_fallback": str(DL_DIR / "hdris" / "dikhololo_night" / "dikhololo_night_2k.hdr"),
    }

    def apply_env(weather: WeatherSnapshot, outdoor_wetness: float, tick: int) -> None:
        # Sun & Moon lights (physically-based lux scale matching HearthLight ~28k cd)
        if sun_prim.IsValid():
            sl = UsdLux.DistantLight(sun_prim)
            sl.GetIntensityAttr().Set(max(0.0, weather.sun_elev) * 4200.0)
            if weather.sun_elev < 0.25:
                sl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.58, 0.28))
            else:
                sl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.96, 0.88))
        if moon_prim.IsValid():
            ml = UsdLux.DistantLight(moon_prim)
            ml.GetIntensityAttr().Set(max(0.0, weather.moon_elev) * 320.0)
        if dome_prim.IsValid():
            dl = UsdLux.DomeLight(dome_prim)
            if weather.sun_elev > 0.28:
                dl.GetTextureFileAttr().Set(hdris["day"])
                dl.GetIntensityAttr().Set(950.0 if weather.weather == "clear" else 520.0)
            elif weather.sun_elev > -0.05:
                dl.GetTextureFileAttr().Set(hdris["sunset"])
                dl.GetIntensityAttr().Set(620.0)
            else:
                stars = hdris["night"] if Path(hdris["night"]).exists() else hdris["night_fallback"]
                dl.GetTextureFileAttr().Set(stars)
                dl.GetIntensityAttr().Set(420.0)
        if hearth_light.IsValid():
            flicker = 1.0 + 0.14 * math.sin(tick * 0.45) + 0.07 * math.sin(tick * 1.13)
            UsdLux.SphereLight(hearth_light).GetIntensityAttr().Set(26000.0 * flicker)
        if lantern_light.IsValid():
            l_flicker = 1.0 + 0.08 * math.sin(tick * 0.72 + 1.1)
            base_l = 400.0 if weather.sun_elev > 0.28 else (16000.0 if weather.sun_elev > -0.05 else 24000.0)
            UsdLux.SphereLight(lantern_light).GetIntensityAttr().Set(base_l * l_flicker)
        if weather.sun_elev > 0.28:
            fill_scale, fill_col = (1.0, (1.0, 0.97, 0.90)) if weather.weather == "clear" else (0.50, (0.86, 0.91, 1.0))
        elif weather.sun_elev > -0.05:
            fill_scale, fill_col = 0.26, (1.0, 0.68, 0.42)
        else:
            fill_scale, fill_col = 0.012, (0.55, 0.68, 1.0)
        for fill_prim, base_int in daylight_fills:
            if fill_prim.IsValid():
                rl = UsdLux.RectLight(fill_prim)
                rl.GetIntensityAttr().Set(base_int * fill_scale)
                rl.GetColorAttr().Set(Gf.Vec3f(*fill_col))
        if water_xform_prim.IsValid():
            tx = UsdShade.Shader(water_xform_prim).GetInput("translation")
            if tx:
                tx.Set(Gf.Vec2f(0.02 * math.sin(tick * 0.15), -0.035 * tick))
        if precip_prim.IsValid():
            img_api = UsdGeom.Imageable(precip_prim)
            if weather.weather in ("rain", "snow") and weather.precip_intensity > 0.01:
                pts = sensors.step_precipitation(weather, dt=0.04)
                # Strictly exclude any droplet inside cabin roof footprint/volume
                in_cabin = (
                    (pts[:, 0] >= -5.95) & (pts[:, 0] <= -1.05)
                    & (pts[:, 1] >= -2.95) & (pts[:, 1] <= 2.95)
                    & (pts[:, 2] <= 2.85)
                )
                ext = pts[~in_cabin][::2]
                pp = UsdGeom.Points(precip_prim)
                pp.GetPointsAttr().Set([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in ext])
                width = 0.006 if weather.weather == "rain" else 0.011
                pp.GetWidthsAttr().Set([width] * len(ext))
                img_api.MakeVisible()
            else:
                img_api.MakeInvisible()
        # Lagarde porous wetness darkening & roughness sharpening on outdoor materials only
        alb_m, rgh_m = lagarde_wetness_factors(outdoor_wetness)
        for sh in wet_surfaces:
            r_in = sh.GetInput("roughness")
            if r_in and not r_in.HasConnectedSource():
                r_in.Set(float(max(0.08, min(1.0, 0.78 * rgh_m))))
            d_in = sh.GetInput("diffuseColor")
            if d_in and not d_in.HasConnectedSource():
                d_in.Set(Gf.Vec3f(0.14 * alb_m, 0.29 * alb_m, 0.10 * alb_m))

    def read_rgb(annot) -> np.ndarray:
        arr = annot.get_data()
        if arr is None or arr.size == 0:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        arr = np.asarray(arr, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return arr[:, :, :3].copy()
        return arr

    def read_tiled_eyes() -> tuple[np.ndarray, np.ndarray]:
        if used_tiled_api == "render_product_tiled":
            mega = read_rgb(eyes_annot)
            h, w = mega.shape[:2]
            # Handle any tile layout (e.g. 3×3 or 4×2) emitted by render_product_tiled
            out_mega = np.zeros((EYE_RES * 2, EYE_RES * 4, 3), dtype=np.uint8)
            eyes = np.zeros((4, 2, EYE_RES, EYE_RES, 3), dtype=np.uint8)
            cols = max(1, w // EYE_RES)
            for idx in range(8):
                sr, sc = idx // cols, idx % cols
                if (sr + 1) * EYE_RES <= h and (sc + 1) * EYE_RES <= w:
                    tile = mega[sr * EYE_RES : (sr + 1) * EYE_RES, sc * EYE_RES : (sc + 1) * EYE_RES]
                    eyes[idx // 2, idx % 2] = tile
                    dr, dc = idx // 4, idx % 4
                    out_mega[dr * EYE_RES : (dr + 1) * EYE_RES, dc * EYE_RES : (dc + 1) * EYE_RES] = tile
            return eyes, out_mega
        eyes = np.zeros((4, 2, EYE_RES, EYE_RES, 3), dtype=np.uint8)
        mega = np.zeros((EYE_RES * 2, EYE_RES * 4, 3), dtype=np.uint8)
        for idx, a in enumerate(eyes_annots):
            tile = read_rgb(a)
            if tile.shape[:2] == (EYE_RES, EYE_RES):
                eyes[idx // 2, idx % 2] = tile
                r, c = idx // 4, idx % 4
                mega[r * EYE_RES : (r + 1) * EYE_RES, c * EYE_RES : (c + 1) * EYE_RES] = tile
        return eyes, mega

    # Start physics timeline
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(18):
        app.update()
    boot_s = round(time.perf_counter() - t_boot, 2)

    agent_positions = np.array(
        [
            [-0.85, 0.25, 0.05],
            [0.45, -0.35, 0.05],
            [1.25, 0.85, 0.05],
            [-2.65, -0.25, 0.05],
        ],
        dtype=np.float32,
    )
    coat_wet = np.zeros(4, dtype=np.float32)
    body_temp = np.full(4, 38.0, dtype=np.float32)
    vdown = np.zeros(4, dtype=np.float32)

    import importlib.metadata
    try:
        isaac_ver = importlib.metadata.version("isaacsim")
    except Exception:
        isaac_ver = "unknown"

    summary: dict = {
        "engine": f"NVIDIA Isaac Sim {isaac_ver}",
        "tiled_api": used_tiled_api,
        "warp_device": sensors.device,
        "boot_seconds": boot_s,
        "renders": {},
    }

    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        scenarios = [
            ("sanctuary_day.png", 0.50, "clear", 0.0, 21.0, 0.0),
            ("sanctuary_sunset_rain.png", 0.72, "rain", 0.9, 11.5, 0.85),
            ("sanctuary_night_hearth.png", 0.02, "snow", 0.7, 1.5, 0.65),
        ]
        for fname, phase, wname, precip, tout, wet_val in scenarios:
            w = circadian_weather_state(phase, weather_override=wname, precip_override=precip, outdoor_temp_override=tout)
            apply_env(w, wet_val, tick=12)
            for _ in range(14):
                app.update()
            vis = read_rgb(vis_annot)
            Image.fromarray(vis).save(snapshot_dir / fname)
            summary["renders"][fname] = {
                "shape": list(vis.shape),
                "mean": round(float(vis.mean()), 2),
                "std": round(float(vis.std()), 2),
            }
            if fname == "sanctuary_day.png":
                eyes, mega = read_tiled_eyes()
                Image.fromarray(mega).save(snapshot_dir / "eyes_tiled_day.png")
                summary["renders"]["eyes_tiled_day.png"] = {
                    "shape": list(mega.shape),
                    "mean": round(float(mega.mean()), 2),
                    "std": round(float(mega.std()), 2),
                }
                cabin_day = read_rgb(cabin_annot)
                Image.fromarray(cabin_day).save(snapshot_dir / "sanctuary_cabin_interior_day.png")
                summary["renders"]["sanctuary_cabin_interior_day.png"] = {
                    "shape": list(cabin_day.shape),
                    "mean": round(float(cabin_day.mean()), 2),
                    "std": round(float(cabin_day.std()), 2),
                }
            if fname == "sanctuary_night_hearth.png":
                cabin_img = read_rgb(cabin_annot)
                Image.fromarray(cabin_img).save(snapshot_dir / "sanctuary_cabin_interior.png")
                summary["renders"]["sanctuary_cabin_interior.png"] = {
                    "shape": list(cabin_img.shape),
                    "mean": round(float(cabin_img.mean()), 2),
                    "std": round(float(cabin_img.std()), 2),
                }

        # Steady-state FPS & VRAM benchmark (day clear, 40 ticks)
        w_bench = circadian_weather_state(0.45, weather_override="clear")
        apply_env(w_bench, 0.0, tick=20)
        for _ in range(10):
            app.update()
        t0 = time.perf_counter()
        n_frames = 40
        for k in range(n_frames):
            app.update()
            _ = sensors.step(agent_positions, vdown, coat_wet, body_temp, w_bench, dt=0.05)
            _ = read_tiled_eyes()
        dt_bench = time.perf_counter() - t0
        summary["fps_steady_state"] = round(n_frames / max(dt_bench, 1e-6), 2)
        summary["vram_used_mb"] = _gpu_vram_used_mb()
        summary["warp_sensor_sample"] = {
            k: [round(float(x), 3) for x in v]
            for k, v in sensors.step(
                agent_positions,
                vdown,
                coat_wet,
                body_temp,
                circadian_weather_state(0.72, weather_override="rain", outdoor_temp_override=9.0),
                dt=0.5,
            ).items()
        }
        (snapshot_dir / "s3_benchmark.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[s3] benchmark: {json.dumps(summary, indent=2)}")

    # Optional live SanctuaryTransport streaming loop
    elif serve_shm or serve_tcp:
        shm = ShmRingTransport(name=serve_shm, create=True) if serve_shm else None
        tick = 0
        try:
            while max_ticks == 0 or tick < max_ticks:
                phase = (0.35 + tick * 0.0001) % 1.0
                w = circadian_weather_state(phase)
                apply_env(w, 0.0, tick=tick)
                app.update()
                env = sensors.step(agent_positions, vdown, coat_wet, body_temp, w, dt=0.05)
                coat_wet = env["coat_wetness"]
                body_temp = env["body_temp_c"]
                eyes, _ = read_tiled_eyes()
                obs = SanctuaryObservation(
                    tick_id=tick,
                    eyes_rgb=eyes,
                    sensors=[
                        {
                            "name": TROOP_NAMES[i],
                            "under_roof": int(env["under_roof"][i]),
                            "ambient_temp_c": round(float(env["ambient_temp_c"][i]), 2),
                            "coat_wetness": round(float(env["coat_wetness"][i]), 3),
                            "body_temp_c": round(float(env["body_temp_c"][i]), 2),
                            "pain_nociception": round(float(env["pain_nociception"][i]), 3),
                        }
                        for i in range(4)
                    ],
                    weather={
                        "phase": w.phase,
                        "sun_elev": w.sun_elev,
                        "outdoor_temp_c": w.outdoor_temp_c,
                        "weather": w.weather,
                    },
                )
                if shm is not None:
                    shm.write(obs)
                tick += 1
        finally:
            if shm is not None:
                shm.close()

    timeline.stop()
    app.close()
    return summary


def run_s4_tcp_server(
    usdc_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    max_ticks: int = 60,
    snapshot_dir: Path | None = None,
    ready_file: Path | None = None,
) -> dict:
    """Thread-safe Isaac Sim 6.3 TCP server driving 40-bone CPG/IK UsdSkel marmosets.

    Receives `SanctuaryMotorPacket`s from Holofield's 4 live `EmbodiedMarmoset3D`
    brains over `TCP_NODELAY`, executes USD/Kit/PhysX/Warp/RTX steps synchronously
    on the main thread, and returns lossless `8×(64,64,3)` RGB + egocentric sensors.
    """
    import importlib.metadata
    import queue

    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "anti_aliasing": 1,
            "multi_gpu": False,
        }
    )

    import carb.settings  # type: ignore[import-not-found]
    import omni.replicator.core as rep  # type: ignore[import-not-found]
    import omni.timeline  # type: ignore[import-not-found]
    import omni.usd  # type: ignore[import-not-found]
    from pxr import Gf, UsdGeom, UsdLux  # type: ignore[import-not-found]

    carb.settings.get_settings().set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)

    from sanctuary.env_sensors import (
        SanctuaryEnvSensors,
        circadian_weather_state,
    )
    from sanctuary.primate_motor import PrimateMotorController, neuromod_to_expression
    from sanctuary.usd_skel_driver import UsdSkelTroopDriver

    t_boot = time.perf_counter()
    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(usdc_path))
    for _ in range(10):
        app.update()
    stage = usd_ctx.get_stage()

    sensors = SanctuaryEnvSensors(usdc_path)
    driver = UsdSkelTroopDriver(stage)
    controllers = {
        name: PrimateMotorController(phase_offset=0.25 * idx)
        for idx, name in enumerate(TROOP_NAMES)
    }

    eye_cam_paths = [
        f"/World/Troop/{name}/eye_{side}_cam"
        for name in TROOP_NAMES
        for side in ("L", "R")
    ]
    used_tiled_api = "render_product_tiled"
    eyes_rp = rep.create.render_product_tiled(
        cameras=eye_cam_paths,
        tile_resolution=(EYE_RES, EYE_RES),
    )
    eyes_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    eyes_annot.attach([eyes_rp])

    vis_rp = rep.create.render_product("/World/Cameras/VisitorCam", (1280, 720))
    vis_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    vis_annot.attach([vis_rp])

    # Gait close-up tracking camera hovering ~1.1 m from Momo & Pip
    cu_cam = UsdGeom.Camera.Define(stage, "/World/Cameras/GaitCloseupCam")
    cu_cam.CreateFocalLengthAttr(34.0)
    cu_cam.CreateHorizontalApertureAttr(36.0)
    cu_cam.CreateVerticalApertureAttr(20.25)
    cu_xf = UsdGeom.Xformable(cu_cam.GetPrim())
    cu_t = cu_xf.AddTranslateOp()
    cu_o = cu_xf.AddOrientOp()
    cu_rp = rep.create.render_product("/World/Cameras/GaitCloseupCam", (960, 540))
    cu_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    cu_annot.attach([cu_rp])

    sun_prim = stage.GetPrimAtPath("/World/Sky/SunLight")
    moon_prim = stage.GetPrimAtPath("/World/Sky/MoonLight")
    dome_prim = stage.GetPrimAtPath("/World/Sky/SkyDome")
    hearth_light = stage.GetPrimAtPath("/World/Cabin/Hearth/HearthLight")
    lantern_light = stage.GetPrimAtPath("/World/Cabin/PorchLantern/LanternLight")
    daylight_fills = [
        (stage.GetPrimAtPath("/World/Cabin/DaylightFill/SouthFill"), 4200.0),
        (stage.GetPrimAtPath("/World/Cabin/DaylightFill/NorthFill"), 3200.0),
        (stage.GetPrimAtPath("/World/Cabin/DaylightFill/EastFill"), 3000.0),
    ]
    water_xform_prim = stage.GetPrimAtPath("/World/Looks/StreamWater/TexTransform")
    precip_prim = stage.GetPrimAtPath("/World/Sky/PrecipPoints")
    hdris = {
        "day": str(DL_DIR / "hdris" / "epping_forest_01" / "epping_forest_01_2k.hdr"),
        "sunset": str(DL_DIR / "hdris" / "belfast_sunset_puresky" / "belfast_sunset_puresky_2k.hdr"),
        "night": str(DL_DIR / "celestial" / "nasa_starmap_2020_4k" / "starmap_2020_4k.exr"),
    }

    def read_rgb(annot) -> np.ndarray:
        arr = annot.get_data()
        if arr is None or arr.size == 0:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        arr = np.asarray(arr, dtype=np.uint8)
        return arr[:, :, :3].copy() if arr.ndim == 3 and arr.shape[2] >= 3 else arr

    def read_tiled_eyes() -> tuple[np.ndarray, np.ndarray]:
        mega = read_rgb(eyes_annot)
        h, w = mega.shape[:2]
        out_mega = np.zeros((EYE_RES * 2, EYE_RES * 4, 3), dtype=np.uint8)
        eyes = np.zeros((4, 2, EYE_RES, EYE_RES, 3), dtype=np.uint8)
        cols = max(1, w // EYE_RES)
        for idx in range(8):
            sr, sc = idx // cols, idx % cols
            if (sr + 1) * EYE_RES <= h and (sc + 1) * EYE_RES <= w:
                tile = mega[sr * EYE_RES : (sr + 1) * EYE_RES, sc * EYE_RES : (sc + 1) * EYE_RES]
                eyes[idx // 2, idx % 2] = tile
                dr, dc = idx // 4, idx % 4
                out_mega[dr * EYE_RES : (dr + 1) * EYE_RES, dc * EYE_RES : (dc + 1) * EYE_RES] = tile
        return eyes, out_mega

    def aim_closeup() -> None:
        m = driver.agents["momo"]
        cam_p = Gf.Vec3d(m.x + 1.05, m.y - 0.85, m.z + 0.48)
        tgt = Gf.Vec3d(m.x, m.y, m.z + 0.22)
        fwd = (tgt - cam_p).GetNormalized()
        right = (fwd ^ Gf.Vec3d(0, 0, 1)).GetNormalized()
        up = (right ^ fwd).GetNormalized()
        mat = Gf.Matrix4d(
            right[0], right[1], right[2], 0.0,
            up[0], up[1], up[2], 0.0,
            -fwd[0], -fwd[1], -fwd[2], 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        q = mat.ExtractRotationQuat()
        cu_t.Set(cam_p)
        cu_o.Set(Gf.Quatf(float(q.GetReal()), *(float(c) for c in q.GetImaginary())))

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(10):
        app.update()
    boot_s = round(time.perf_counter() - t_boot, 2)

    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    # Thread-safe mailbox between TcpSanctuaryServer thread and Kit main thread
    req_q: queue.Queue = queue.Queue()

    def _enqueue(pkt: SanctuaryMotorPacket) -> SanctuaryObservation:
        res_q: queue.Queue = queue.Queue(maxsize=1)
        req_q.put((pkt, res_q))
        return res_q.get(timeout=30.0)

    server = TcpSanctuaryServer(_enqueue, host=host, port=port)
    actual_port = server.port
    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        ready_file.write_text(json.dumps({"host": host, "port": actual_port, "boot_seconds": boot_s}) + "\n", encoding="utf-8")
    print(f"[s4-server] READY on {host}:{actual_port} (boot={boot_s}s)", flush=True)

    coat_wet = np.zeros(4, dtype=np.float32)
    body_temp = np.full(4, 38.0, dtype=np.float32)
    dt = 0.06
    tick_times: list[float] = []
    tick = 0

    try:
        while max_ticks == 0 or tick < max_ticks:
            try:
                pkt, res_q = req_q.get(timeout=0.5)
            except queue.Empty:
                continue
            t0 = time.perf_counter()

            # Smooth circadian progression across the rollout (bright day -> warm golden dusk)
            phase = 0.45 + 0.24 * (tick / max(1, max_ticks))
            w = circadian_weather_state(phase, weather_override="rain" if tick >= int(0.65 * max_ticks) else "clear")
            if sun_prim.IsValid():
                UsdLux.DistantLight(sun_prim).GetIntensityAttr().Set(max(0.0, w.sun_elev) * 4200.0)
            if moon_prim.IsValid():
                UsdLux.DistantLight(moon_prim).GetIntensityAttr().Set(max(0.0, w.moon_elev) * 260.0)
            if dome_prim.IsValid():
                dl = UsdLux.DomeLight(dome_prim)
                dl.GetTextureFileAttr().Set(hdris["day"] if w.sun_elev > 0.28 else hdris["sunset"])
                dl.GetIntensityAttr().Set(920.0 if w.weather == "clear" else 560.0)
            if hearth_light.IsValid():
                flicker = 1.0 + 0.14 * math.sin(tick * 0.45)
                UsdLux.SphereLight(hearth_light).GetIntensityAttr().Set(26000.0 * flicker)
            if lantern_light.IsValid():
                base_l = 400.0 if w.sun_elev > 0.28 else 18000.0
                UsdLux.SphereLight(lantern_light).GetIntensityAttr().Set(base_l)
            if w.sun_elev > 0.28:
                fill_scale, fill_col = (1.0, (1.0, 0.97, 0.90)) if w.weather == "clear" else (0.50, (0.86, 0.91, 1.0))
            elif w.sun_elev > -0.05:
                fill_scale, fill_col = 0.26, (1.0, 0.68, 0.42)
            else:
                fill_scale, fill_col = 0.012, (0.55, 0.68, 1.0)
            for fill_prim, base_int in daylight_fills:
                if fill_prim.IsValid():
                    rl = UsdLux.RectLight(fill_prim)
                    rl.GetIntensityAttr().Set(base_int * fill_scale)
                    rl.GetColorAttr().Set(Gf.Vec3f(*fill_col))
            if water_xform_prim.IsValid():
                from pxr import UsdShade  # type: ignore[import-not-found]
                tx = UsdShade.Shader(water_xform_prim).GetInput("translation")
                if tx:
                    tx.Set(Gf.Vec2f(0.02 * math.sin(tick * 0.15), -0.035 * tick))
            if precip_prim.IsValid():
                img_api = UsdGeom.Imageable(precip_prim)
                if w.weather in ("rain", "snow") and w.precip_intensity > 0.01:
                    pts = sensors.step_precipitation(w, dt=0.04)
                    in_cabin = (
                        (pts[:, 0] >= -5.95) & (pts[:, 0] <= -1.05)
                        & (pts[:, 1] >= -2.95) & (pts[:, 1] <= 2.95)
                        & (pts[:, 2] <= 2.85)
                    )
                    ext = pts[~in_cabin][::2]
                    pp = UsdGeom.Points(precip_prim)
                    pp.GetPointsAttr().Set([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in ext])
                    pp.GetWidthsAttr().Set([0.006 if w.weather == "rain" else 0.011] * len(ext))
                    img_api.MakeVisible()
                else:
                    img_api.MakeInvisible()

            cmds = list(pkt.commands)
            for idx, name in enumerate(TROOP_NAMES):
                cmd = cmds[idx] if idx < len(cmds) else {}
                fwd = float(cmd.get("fwd", 0.0))
                strafe = float(cmd.get("strafe", 0.0))
                b_dyaw = float(cmd.get("body_dyaw", 0.0))
                h_dyaw = float(cmd.get("head_dyaw", 0.0))
                h_pitch = float(cmd.get("head_pitch", 0.0))
                z_fix = float(cmd.get("z_fix", 1.2))
                ne = float(cmd.get("ne", 0.25))
                da = float(cmd.get("da", 0.0))
                sero = float(cmd.get("serotonin", 0.3))
                pain = float(cmd.get("pain", 0.0))
                hunger = float(cmd.get("hunger", 0.3))
                ag_prev = driver.agents[name]

                deltas = controllers[name].step(
                    fwd_speed=fwd,
                    strafe_speed=strafe,
                    body_dyaw=b_dyaw,
                    head_dyaw=h_dyaw,
                    head_pitch=h_pitch,
                    z_fix_m=z_fix,
                    arousal_ne=ne,
                    eating=(ag_prev.eating_timer > 0.0),
                    dt=dt,
                )
                driver.step_agent(
                    name,
                    fwd=fwd,
                    strafe=strafe,
                    body_dyaw=b_dyaw,
                    head_yaw=controllers[name].state.head_yaw,
                    head_pitch=controllers[name].state.head_pitch,
                    vergence_rad=controllers[name].state.vergence_rad,
                    joint_deltas=deltas,
                    dt=dt,
                )
                expr_w = neuromod_to_expression(da=da, ne=ne, serotonin=sero, pain=pain, hunger=hunger)
                apply_expression_weights(stage, f"/World/Troop/{name}", expr_w)

            driver.step_world_props(dt=dt)
            aim_closeup()
            env = sensors.step(driver.positions_array(), driver.down_speeds_array(), coat_wet, body_temp, w, dt=dt)
            coat_wet = env["coat_wetness"]
            body_temp = env["body_temp_c"]

            app.update()
            eyes, mega = read_tiled_eyes()

            if snapshot_dir is not None:
                if tick in (0, max_ticks // 2, max_ticks - 1):
                    vis = read_rgb(vis_annot)
                    Image.fromarray(vis).save(snapshot_dir / f"s4_frame_{tick:03d}.png")
                    if tick == max_ticks - 1:
                        Image.fromarray(mega).save(snapshot_dir / f"s4_eyes_{tick:03d}.png")
                if tick == max_ticks // 2:
                    cu = read_rgb(cu_annot)
                    Image.fromarray(cu).save(snapshot_dir / "s4_closeup_gait.png")

            tick_times.append(time.perf_counter() - t0)
            obs = SanctuaryObservation(
                tick_id=tick,
                eyes_rgb=eyes,
                sensors=[
                    {
                        "name": name,
                        "under_roof": int(env["under_roof"][i]),
                        "ambient_temp_c": round(float(env["ambient_temp_c"][i]), 2),
                        "coat_wetness": round(float(env["coat_wetness"][i]), 3),
                        "body_temp_c": round(float(env["body_temp_c"][i]), 2),
                        "pain_nociception": round(float(env["pain_nociception"][i]), 3),
                        "bumped": bool(driver.agents[name].bumped),
                        "reward": round(float(driver.agents[name].reward_pending), 3),
                        "proprio_vel_3d": [round(float(v), 3) for v in driver.agents[name].vel_xyz],
                        "distance_m": round(float(driver.agents[name].distance_m), 4),
                        "max_joint_deg": round(float(driver.agents[name].max_joint_deg), 2),
                        "fruits_eaten": int(driver.agents[name].fruits_eaten),
                        "drinks": int(driver.agents[name].drinks),
                        "head_yaw": round(float(driver.agents[name].head_yaw), 4),
                        "head_pitch": round(float(driver.agents[name].head_pitch), 4),
                    }
                    for i, name in enumerate(TROOP_NAMES)
                ],
                weather={
                    "phase": round(w.phase, 4),
                    "sun_elev": round(w.sun_elev, 4),
                    "outdoor_temp_c": round(w.outdoor_temp_c, 2),
                    "weather": w.weather,
                    "raining": w.weather == "rain",
                    "snowing": w.weather == "snow",
                },
            )
            res_q.put(obs)
            tick += 1
    finally:
        server.close()
        timeline.stop()
        try:
            isaac_ver = importlib.metadata.version("isaacsim")
        except Exception:
            isaac_ver = "unknown"
        stats = {
            "engine": f"NVIDIA Isaac Sim {isaac_ver}",
            "tiled_api": used_tiled_api,
            "warp_device": sensors.device,
            "boot_seconds": boot_s,
            "ticks_served": tick,
            "mean_server_ms": round(float(np.mean(tick_times)) * 1000.0, 2) if tick_times else 0.0,
            "fps_closed_loop": round(1.0 / max(float(np.mean(tick_times)), 1e-6), 2) if tick_times else 0.0,
            "vram_used_mb": _gpu_vram_used_mb(),
            "agents": {
                name: {
                    "distance_m": round(float(driver.agents[name].distance_m), 4),
                    "max_joint_deg": round(float(driver.agents[name].max_joint_deg), 2),
                    "fruits_eaten": int(driver.agents[name].fruits_eaten),
                    "drinks": int(driver.agents[name].drinks),
                    "final_under_roof": int(sensors.query_under_roof(driver.positions_array())[i]),
                }
                for i, name in enumerate(TROOP_NAMES)
            },
        }
        if snapshot_dir is not None:
            (snapshot_dir / "s4_server_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"[s4-server] DONE: {json.dumps(stats)}", flush=True)
        app.close()
        return stats
