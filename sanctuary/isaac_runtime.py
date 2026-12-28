"""NVIDIA Isaac Sim 6.3 headless runtime for Holofield-Sanctuary (Wave A / v0.4.0).

Uses:
  - 1 `render_product_tiled` packing all 8 stereo eye cameras (4x2 x 64x64 = 256x128)
    with lossless uncompressed `uint8` RGB readback.
  - 1 `RenderProduct` (1280x720) for the Visitor / Spectator view + Cabin Interior cam.
  - Continuous circadian sun/moon arc, `dikhololo_night_2k.hdr` night fill + upper-
    hemisphere NASA 4K `StarDome`, subtle RTX distance fog, warm hearth-bounce GI at
    night, real Lagarde wetness via `UsdUVTexture.scale` + `clearcoat`, and GPU Warp
    velocity-aligned `BasisCurves` rain streaks + fluttering low-emissive snow.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
import queue
import subprocess
import time
from pathlib import Path
from typing import Dict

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
VISITOR_CAM_POS = np.array([3.25, -3.35, 2.20], dtype=np.float32)


def apply_expression_weights(stage, prim_root: str, weights: Dict[str, float]) -> int:
    """Drive `UsdSkel.BlendShape` expression weights on any bound character meshes."""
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
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return -1.0


def _configure_rtx_settings(settings) -> None:
    """Enable fractional cutout opacity for crisp leaves & subtle RTX distance fog."""
    settings.set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
    settings.set_bool("/rtx/fog/enabled", True)
    settings.set_float("/rtx/fog/fogStartDist", 13.0)
    settings.set_float("/rtx/fog/fogEndDist", 65.0)
    settings.set_float("/rtx/fog/fogColorIntensity", 0.35)


class _EnvironmentRig:
    """Shared dynamic sky, light, fog, Lagarde wetness & precipitation controller."""

    def __init__(self, stage, sensors, settings) -> None:
        from pxr import UsdGeom, UsdShade  # type: ignore[import-not-found]

        self.stage = stage
        self.sensors = sensors
        self.settings = settings

        self.sun_prim = stage.GetPrimAtPath("/World/Sky/SunLight")
        self.moon_prim = stage.GetPrimAtPath("/World/Sky/MoonLight")
        self.moon_orb = stage.GetPrimAtPath("/World/Sky/MoonOrb")
        self.dome_prim = stage.GetPrimAtPath("/World/Sky/SkyDome")
        self.star_dome = stage.GetPrimAtPath("/World/Sky/StarDome")
        self.hearth_light = stage.GetPrimAtPath("/World/Cabin/Hearth/HearthLight")
        self.lantern_light = stage.GetPrimAtPath("/World/Cabin/PorchLantern/LanternLight")
        self.water_xform_prim = stage.GetPrimAtPath("/World/Looks/StreamWater/TexTransform")
        self.snow_prim = stage.GetPrimAtPath("/World/Sky/PrecipPoints")
        self.rain_prim = stage.GetPrimAtPath("/World/Sky/RainCurves")

        self.daylight_fills = [
            (stage.GetPrimAtPath("/World/Cabin/DaylightFill/SouthFill"), 5400.0, "south"),
            (stage.GetPrimAtPath("/World/Cabin/DaylightFill/NorthFill"), 4200.0, "north"),
            (stage.GetPrimAtPath("/World/Cabin/DaylightFill/EastFill"), 3800.0, "east"),
        ]

        # Pre-cache Xform rotate ops for SunLight, MoonLight, SkyDome & MoonOrb translate
        self._sun_ops = UsdGeom.Xformable(self.sun_prim).GetOrderedXformOps() if self.sun_prim.IsValid() else []
        self._moon_ops = UsdGeom.Xformable(self.moon_prim).GetOrderedXformOps() if self.moon_prim.IsValid() else []
        self._dome_ops = UsdGeom.Xformable(self.dome_prim).GetOrderedXformOps() if self.dome_prim.IsValid() else []
        self._orb_ops = UsdGeom.Xformable(self.moon_orb).GetOrderedXformOps() if self.moon_orb.IsValid() else []

        # Pre-cache wettable materials (supports BOTH textured UsdUVTexture.scale & untextured fallback!)
        self.wet_entries = []
        for prim in stage.Traverse():
            attr = prim.GetAttribute("holofield:wettable")
            if attr and attr.Get():
                pbr_p = stage.GetPrimAtPath(f"{prim.GetPath()}/PreviewSurface")
                if not pbr_p.IsValid():
                    continue
                alb_p = stage.GetPrimAtPath(f"{prim.GetPath()}/AlbedoTex")
                rgh_p = stage.GetPrimAtPath(f"{prim.GetPath()}/RoughTex")
                base_a = prim.GetAttribute("holofield:baseAlbedoScale")
                base_a_v = tuple(float(c) for c in base_a.Get()) if (base_a and base_a.Get() is not None) else (1.0, 1.0, 1.0)
                base_r = prim.GetAttribute("holofield:baseRoughScale")
                base_r_v = float(base_r.Get()) if (base_r and base_r.Get() is not None) else 1.0
                self.wet_entries.append((
                    UsdShade.Shader(pbr_p),
                    UsdShade.Shader(alb_p) if alb_p.IsValid() else None,
                    UsdShade.Shader(rgh_p) if rgh_p.IsValid() else None,
                    base_a_v,
                    base_r_v,
                ))

        self.hdris = {
            "day": str(DL_DIR / "hdris" / "epping_forest_01" / "epping_forest_01_2k.hdr"),
            "sunset": str(DL_DIR / "hdris" / "belfast_sunset_puresky" / "belfast_sunset_puresky_2k.hdr"),
            "night": str(DL_DIR / "hdris" / "dikhololo_night" / "dikhololo_night_2k.hdr"),
        }

    def apply(self, weather, outdoor_wetness: float, tick: int, *, step_precip: bool = True) -> None:
        from pxr import Gf, UsdGeom, UsdLux, UsdShade  # type: ignore[import-not-found]
        from sanctuary.env_sensors import lagarde_wetness_factors

        # Continuous circadian sun & moon arc
        az_deg = (360.0 * weather.phase - 90.0) % 360.0
        raw_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, weather.sun_elev))))
        sun_elev_active = max(8.0, raw_elev_deg)
        if self.sun_prim.IsValid():
            sl = UsdLux.DistantLight(self.sun_prim)
            if weather.sun_elev > 0.28:
                sun_int = (weather.sun_elev * 4200.0) * (1.0 if weather.weather == "clear" else 0.26)
                sun_ang = 1.6 if weather.weather == "clear" else 10.0
            elif weather.sun_elev > -0.05:
                sun_int = max(0.0, (weather.sun_elev + 0.05) / 0.33) * 2600.0
                sun_ang = 4.2 if weather.weather == "clear" else 11.0
            else:
                sun_int = 0.0
                sun_ang = 1.6
            sl.GetIntensityAttr().Set(float(sun_int))
            sl.GetAngleAttr().Set(float(sun_ang))
            sl.GetColorTemperatureAttr().Set(float(weather.cct_kelvin))
            if weather.sun_elev < 0.24:
                sl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.56, 0.26))
            elif weather.weather != "clear":
                sl.GetColorAttr().Set(Gf.Vec3f(0.84, 0.90, 1.0))
            else:
                sl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.96, 0.88))
            if len(self._sun_ops) >= 2:
                self._sun_ops[0].Set(float(az_deg))
                self._sun_ops[1].Set(float(90.0 - sun_elev_active))

        moon_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, weather.moon_elev))))
        if self.moon_prim.IsValid():
            ml = UsdLux.DistantLight(self.moon_prim)
            ml.GetIntensityAttr().Set(max(0.0, weather.moon_elev) * 420.0)
            if len(self._moon_ops) >= 2:
                self._moon_ops[0].Set(float((az_deg + 180.0) % 360.0))
                self._moon_ops[1].Set(float(90.0 - max(10.0, moon_elev_deg)))
        if self.moon_orb.IsValid():
            if weather.moon_elev > 0.04 and len(self._orb_ops) >= 1:
                rad = 52.0
                elev_r = math.radians(max(14.0, moon_elev_deg * 0.65))
                az_r = math.radians(125.0 + 30.0 * weather.phase)
                self._orb_ops[0].Set(Gf.Vec3d(
                    rad * math.cos(elev_r) * math.cos(az_r),
                    rad * math.cos(elev_r) * math.sin(az_r),
                    rad * math.sin(elev_r),
                ))
                UsdGeom.Imageable(self.moon_orb).MakeVisible()
            else:
                UsdGeom.Imageable(self.moon_orb).MakeInvisible()

        # Primary HDRI sky dome + upper-hemisphere NASA 4K StarDome + subtle RTX fog color
        if self.dome_prim.IsValid():
            dl = UsdLux.DomeLight(self.dome_prim)
            if weather.sun_elev > 0.28:
                dl.GetTextureFileAttr().Set(self.hdris["day"])
                if weather.weather == "clear":
                    dl.GetIntensityAttr().Set(920.0)
                    dl.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
                    self.settings.set_float("/rtx/fog/fogColorIntensity", 0.22)
                else:
                    dl.GetIntensityAttr().Set(560.0)
                    dl.GetColorAttr().Set(Gf.Vec3f(0.76, 0.82, 0.92))
                    self.settings.set_float("/rtx/fog/fogColorIntensity", 0.55)
                if self._dome_ops:
                    self._dome_ops[0].Set(0.0)
            elif weather.sun_elev > -0.05:
                dl.GetTextureFileAttr().Set(self.hdris["sunset"])
                dl.GetIntensityAttr().Set(640.0)
                dl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.88, 0.80))
                self.settings.set_float("/rtx/fog/fogColorIntensity", 0.48)
                if self._dome_ops:
                    self._dome_ops[0].Set(float((az_deg + 45.0) % 360.0))
            else:
                # Readable blue-silver night sky fill via dikhololo_night_2k.hdr!
                dl.GetTextureFileAttr().Set(self.hdris["night"])
                dl.GetIntensityAttr().Set(520.0)
                dl.GetColorAttr().Set(Gf.Vec3f(0.72, 0.82, 1.0))
                self.settings.set_float("/rtx/fog/fogColorIntensity", 0.28)
                if self._dome_ops:
                    self._dome_ops[0].Set(float((az_deg + 90.0) % 360.0))

        if self.star_dome.IsValid():
            if weather.star_alpha > 0.12:
                UsdGeom.Imageable(self.star_dome).MakeVisible()
            else:
                UsdGeom.Imageable(self.star_dome).MakeInvisible()

        # Hearth fire & Porch lantern flicker
        flicker = 1.0 + 0.14 * math.sin(tick * 0.45) + 0.07 * math.sin(tick * 1.13)
        if self.hearth_light.IsValid():
            UsdLux.SphereLight(self.hearth_light).GetIntensityAttr().Set(24000.0 * flicker)
        if self.lantern_light.IsValid():
            l_flicker = 1.0 + 0.08 * math.sin(tick * 0.72 + 1.1)
            base_l = 200.0 if weather.sun_elev > 0.28 else (45000.0 if weather.sun_elev > -0.05 else 85000.0)
            UsdLux.SphereLight(self.lantern_light).GetIntensityAttr().Set(base_l * l_flicker)

        # Dual role for existing 3 RectLights (ZERO extra lights!): daytime sky bounce vs. night hearth GI
        for fill_prim, base_int, tag in self.daylight_fills:
            if not fill_prim.IsValid():
                continue
            rl = UsdLux.RectLight(fill_prim)
            if weather.sun_elev > 0.28:
                scale, col = (1.0, (1.0, 0.97, 0.90)) if weather.weather == "clear" else (0.50, (0.86, 0.91, 1.0))
                rl.GetIntensityAttr().Set(base_int * scale)
                rl.GetColorAttr().Set(Gf.Vec3f(*col))
            elif weather.sun_elev > -0.05:
                rl.GetIntensityAttr().Set(base_int * 0.28)
                rl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.68, 0.42))
            else:
                if tag in ("south", "north"):
                    # Warm indirect hearth bounce illuminating walls, ceiling & Luna!
                    rl.GetIntensityAttr().Set(950.0 * flicker)
                    rl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.52, 0.22))
                else:
                    # Subtle cool moonlight rim near East window
                    rl.GetIntensityAttr().Set(180.0)
                    rl.GetColorAttr().Set(Gf.Vec3f(0.48, 0.68, 1.0))

        # Stream normal scroll
        if self.water_xform_prim.IsValid():
            tx = UsdShade.Shader(self.water_xform_prim).GetInput("translation")
            if tx:
                tx.Set(Gf.Vec2f(0.02 * math.sin(tick * 0.15), -0.035 * tick))

        # REAL Lagarde porous wetness modulation (works on BOTH textured & untextured materials!)
        w_clamped = max(0.0, min(1.0, float(outdoor_wetness)))
        alb_m, rgh_m = lagarde_wetness_factors(w_clamped)
        cc_val = 0.78 * (w_clamped ** 1.3)
        cc_rgh = 0.04 + 0.12 * (1.0 - w_clamped)
        for pbr_sh, alb_sh, rgh_sh, base_a, base_r in self.wet_entries:
            if alb_sh is not None:
                sc_in = alb_sh.GetInput("scale")
                if sc_in:
                    sc_in.Set(Gf.Vec4f(base_a[0] * alb_m, base_a[1] * alb_m, base_a[2] * alb_m, 1.0))
            else:
                d_in = pbr_sh.GetInput("diffuseColor")
                if d_in and not d_in.HasConnectedSource():
                    d_in.Set(Gf.Vec3f(0.20 * alb_m, 0.24 * alb_m, 0.14 * alb_m))
            if rgh_sh is not None:
                rs_in = rgh_sh.GetInput("scale")
                if rs_in:
                    r_eff = max(0.22, base_r * (1.0 - 0.68 * w_clamped))
                    rs_in.Set(Gf.Vec4f(r_eff, r_eff, r_eff, 1.0))
            else:
                r_in = pbr_sh.GetInput("roughness")
                if r_in and not r_in.HasConnectedSource():
                    r_in.Set(float(max(0.08, min(1.0, 0.78 * rgh_m))))
            cc_in = pbr_sh.GetInput("clearcoat")
            if cc_in:
                cc_in.Set(float(cc_val))
            ccr_in = pbr_sh.GetInput("clearcoatRoughness")
            if ccr_in:
                ccr_in.Set(float(cc_rgh))

        # Precipitation: BasisCurves velocity-aligned rain streaks vs. low-emissive fluttering snow
        if weather.weather == "rain" and weather.precip_intensity > 0.01:
            pts = self.sensors.step_precipitation(weather, dt=0.04) if step_precip else self.sensors.precip_pos
            in_cab = (pts[:, 0] >= -5.98) & (pts[:, 0] <= -1.02) & (pts[:, 1] >= -2.98) & (pts[:, 1] <= 2.98) & (pts[:, 2] <= 3.62)
            ext = pts[~in_cab]
            if self.rain_prim.IsValid() and len(ext) > 0:
                streak = np.array([-0.028 * weather.wind_speed, -0.058 * weather.wind_speed, 0.26], dtype=np.float32)
                ext_s = ext[:1400]
                hw = 0.0028
                verts = []
                counts = []
                indices = []
                for idx_r, p in enumerate(ext_s):
                    px, py, pz = float(p[0]), float(p[1]), float(p[2])
                    qx, qy, qz = px + float(streak[0]), py + float(streak[1]), pz + float(streak[2])
                    base_i = idx_r * 4
                    verts.extend([
                        Gf.Vec3f(px - hw, py - hw, pz),
                        Gf.Vec3f(px + hw, py + hw, pz),
                        Gf.Vec3f(qx + hw, qy + hw, qz),
                        Gf.Vec3f(qx - hw, qy - hw, qz),
                    ])
                    counts.append(4)
                    indices.extend([base_i, base_i + 1, base_i + 2, base_i + 3])
                rm = UsdGeom.Mesh(self.rain_prim)
                rm.GetPointsAttr().Set(verts)
                rm.GetFaceVertexCountsAttr().Set(counts)
                rm.GetFaceVertexIndicesAttr().Set(indices)
                UsdGeom.Imageable(self.rain_prim).MakeVisible()
            if self.snow_prim.IsValid():
                UsdGeom.Imageable(self.snow_prim).MakeInvisible()
        elif weather.weather == "snow" and weather.precip_intensity > 0.01:
            pts = self.sensors.step_precipitation(weather, dt=0.04) if step_precip else self.sensors.precip_pos
            in_cab = (pts[:, 0] >= -5.98) & (pts[:, 0] <= -1.02) & (pts[:, 1] >= -2.98) & (pts[:, 1] <= 2.98) & (pts[:, 2] <= 3.62)
            dist_cam = np.linalg.norm(pts - VISITOR_CAM_POS[None, :], axis=1)
            ext = pts[(~in_cab) & (dist_cam > 1.15)][:1400]
            if self.snow_prim.IsValid():
                pp = UsdGeom.Points(self.snow_prim)
                pp.GetPointsAttr().Set([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in ext])
                pp.GetWidthsAttr().Set([0.0055] * len(ext))
                UsdGeom.Imageable(self.snow_prim).MakeVisible()
            if self.rain_prim.IsValid():
                UsdGeom.Imageable(self.rain_prim).MakeInvisible()
        else:
            if self.snow_prim.IsValid():
                UsdGeom.Imageable(self.snow_prim).MakeInvisible()
            if self.rain_prim.IsValid():
                UsdGeom.Imageable(self.rain_prim).MakeInvisible()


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

    from sanctuary.env_sensors import SanctuaryEnvSensors, circadian_weather_state

    settings = carb.settings.get_settings()
    _configure_rtx_settings(settings)

    t_boot = time.perf_counter()
    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(usdc_path))
    for _ in range(10):
        app.update()
    stage = usd_ctx.get_stage()

    sensors = SanctuaryEnvSensors(usdc_path)
    env_rig = _EnvironmentRig(stage, sensors, settings)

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

    cabin_rp = rep.create.render_product("/World/Cameras/CabinHearthCam", (960, 540))
    cabin_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    cabin_annot.attach([cabin_rp])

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

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(18):
        app.update()
    boot_s = round(time.perf_counter() - t_boot, 2)

    agent_positions = np.array(
        [
            [-0.85, 0.25, 0.08],
            [0.45, -0.35, 0.05],
            [1.25, 0.85, 0.05],
            [-2.65, -0.25, 0.05],
        ],
        dtype=np.float32,
    )
    coat_wet = np.zeros(4, dtype=np.float32)
    body_temp = np.full(4, 38.0, dtype=np.float32)
    vdown = np.zeros(4, dtype=np.float32)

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
            for k in range(14):
                env_rig.apply(w, wet_val, tick=12 + k, step_precip=True)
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

        w_bench = circadian_weather_state(0.45, weather_override="clear")
        env_rig.apply(w_bench, 0.0, tick=20, step_precip=False)
        for _ in range(10):
            app.update()
        t0 = time.perf_counter()
        n_frames = 40
        for _ in range(n_frames):
            app.update()
            _ = sensors.step(agent_positions, vdown, coat_wet, body_temp, w_bench, dt=0.05)
            _ = read_tiled_eyes()
        dt_bench = time.perf_counter() - t0
        summary["fps_steady_state"] = round(n_frames / max(dt_bench, 1e-6), 2)
        summary["vram_used_mb"] = _gpu_vram_used_mb()
        summary["warp_sensor_sample"] = {
            k: [round(float(x), 3) for x in v]
            for k, v in sensors.step(
                agent_positions, vdown, coat_wet, body_temp,
                circadian_weather_state(0.72, weather_override="rain", outdoor_temp_override=9.0),
                dt=0.5,
            ).items()
        }
        (snapshot_dir / "s3_benchmark.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[s3] benchmark: {json.dumps(summary, indent=2)}")

    elif serve_shm or serve_tcp:
        shm = ShmRingTransport(name=serve_shm, create=True) if serve_shm else None
        tick = 0
        try:
            while max_ticks == 0 or tick < max_ticks:
                phase = (0.35 + tick * 0.0001) % 1.0
                w = circadian_weather_state(phase)
                env_rig.apply(w, float(coat_wet.mean()), tick=tick)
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
    """Thread-safe Isaac Sim 6.3 TCP server driving 40-bone CPG/IK UsdSkel marmosets."""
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
    from pxr import Gf, UsdGeom  # type: ignore[import-not-found]

    from sanctuary.env_sensors import SanctuaryEnvSensors, circadian_weather_state
    from sanctuary.primate_motor import PrimateMotorController, neuromod_to_expression
    from sanctuary.usd_skel_driver import UsdSkelTroopDriver

    settings = carb.settings.get_settings()
    _configure_rtx_settings(settings)

    t_boot = time.perf_counter()
    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(usdc_path))
    for _ in range(10):
        app.update()
    stage = usd_ctx.get_stage()

    sensors = SanctuaryEnvSensors(usdc_path)
    env_rig = _EnvironmentRig(stage, sensors, settings)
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
    outdoor_wet = 0.0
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

            phase = 0.45 + 0.24 * (tick / max(1, max_ticks))
            is_rain = tick >= int(0.65 * max_ticks)
            w = circadian_weather_state(phase, weather_override="rain" if is_rain else "clear")
            outdoor_wet = min(1.0, outdoor_wet + 0.04) if is_rain else max(0.0, outdoor_wet - 0.02)
            env_rig.apply(w, outdoor_wet, tick=tick)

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
