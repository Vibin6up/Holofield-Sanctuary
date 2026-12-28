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

    import omni.replicator.core as rep  # type: ignore[import-not-found]
    import omni.timeline  # type: ignore[import-not-found]
    import omni.usd  # type: ignore[import-not-found]
    from pxr import Gf, UsdGeom, UsdLux, UsdShade  # type: ignore[import-not-found]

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

    # Pre-cache lighting & outdoor wettable material prims
    sun_prim = stage.GetPrimAtPath("/World/Sky/SunLight")
    moon_prim = stage.GetPrimAtPath("/World/Sky/MoonLight")
    dome_prim = stage.GetPrimAtPath("/World/Sky/SkyDome")
    hearth_light = stage.GetPrimAtPath("/World/Cabin/Hearth/HearthLight")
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
        "night": str(DL_DIR / "hdris" / "dikhololo_night" / "dikhololo_night_2k.hdr"),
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
            ml.GetIntensityAttr().Set(max(0.0, weather.moon_elev) * 260.0)
        if dome_prim.IsValid():
            dl = UsdLux.DomeLight(dome_prim)
            if weather.sun_elev > 0.28:
                dl.GetTextureFileAttr().Set(hdris["day"])
                dl.GetIntensityAttr().Set(950.0 if weather.weather == "clear" else 520.0)
            elif weather.sun_elev > -0.05:
                dl.GetTextureFileAttr().Set(hdris["sunset"])
                dl.GetIntensityAttr().Set(620.0)
            else:
                dl.GetTextureFileAttr().Set(hdris["night"])
                dl.GetIntensityAttr().Set(360.0)
        if hearth_light.IsValid():
            flicker = 1.0 + 0.14 * math.sin(tick * 0.45) + 0.07 * math.sin(tick * 1.13)
            UsdLux.SphereLight(hearth_light).GetIntensityAttr().Set(28000.0 * flicker)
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
