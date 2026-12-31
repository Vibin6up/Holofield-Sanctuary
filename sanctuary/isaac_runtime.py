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
import threading
import time
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2  # type: ignore[import-not-found]
except Exception:
    _cv2 = None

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


_EXPR_CACHE: dict[tuple[int, str], list[tuple[object, list[str], list[float] | None]]] = {}


def apply_expression_weights(stage, prim_root: str, weights: Dict[str, float]) -> int:
    """Drive `UsdSkel.BlendShape` weights & apply cached in-memory mesh deltas (Fabric-safe!).

    Isaac Sim 6.3 Fabric `UsdSkel` can skip blendshape deformation on runtime-rebound
    `LiveAnim` prims. We therefore both keep `LiveAnim.blendShapeWeights` updated AND
    apply the exact authored `UsdSkel.BlendShape` vertex deltas onto `head_mesh` (cached
    once, dirty-gated, `< 0.05 ms`, zero file edits, never touching eye meshes!).
    """
    from pxr import UsdGeom, UsdSkel, Vt  # type: ignore[import-not-found]

    key = (id(stage), prim_root)
    targets = _EXPR_CACHE.get(key)
    if targets is None:
        root = stage.GetPrimAtPath(prim_root)
        if not root.IsValid():
            return 0
        targets = []
        for prim in stage.Traverse():
            pstr = str(prim.GetPath())
            if not pstr.startswith(prim_root):
                continue
            if not prim.HasAPI(UsdSkel.BindingAPI):
                continue
            binding = UsdSkel.BindingAPI(prim)
            bs_attr = binding.GetBlendShapesAttr()
            bs_names = [str(t) for t in (bs_attr.Get() or [])] if bs_attr else []
            if not bs_names:
                continue
            # Resolve animation source (either directly on mesh or on its bound Skeleton)
            anim_targets = list(binding.GetAnimationSourceRel().GetTargets())
            if not anim_targets:
                skel_targets = list(binding.GetSkeletonRel().GetTargets())
                if skel_targets:
                    sp = stage.GetPrimAtPath(skel_targets[0])
                    if sp.IsValid() and sp.HasAPI(UsdSkel.BindingAPI):
                        anim_targets = list(UsdSkel.BindingAPI(sp).GetAnimationSourceRel().GetTargets())
            if not anim_targets:
                for p2 in stage.Traverse():
                    p2s = str(p2.GetPath())
                    if p2s.startswith(prim_root) and p2.IsA(UsdSkel.Animation) and p2.GetName() == "LiveAnim":
                        anim_targets = [p2.GetPath()]
                        break
            anim = UsdSkel.Animation(stage.GetPrimAtPath(anim_targets[0])) if anim_targets else None
            if anim:
                anim.GetBlendShapesAttr().Set(Vt.TokenArray(bs_names))

            # Cache rest points & exact UsdSkel.BlendShape offsets once for direct deformation
            mesh_geom = UsdGeom.Mesh(prim) if prim.IsA(UsdGeom.Mesh) else None
            base_pts = None
            bs_deltas: list[tuple[str, np.ndarray | None, np.ndarray]] = []
            if mesh_geom is not None:
                pts_raw = mesh_geom.GetPointsAttr().Get()
                if pts_raw is not None:
                    base_pts = np.asarray(pts_raw, dtype=np.float32).copy()
                    bs_targs = list(binding.GetBlendShapeTargetsRel().GetTargets())
                    for nm, tp in zip(bs_names, bs_targs):
                        tprim = stage.GetPrimAtPath(tp)
                        if not tprim.IsValid():
                            continue
                        bshape = UsdSkel.BlendShape(tprim)
                        off_raw = bshape.GetOffsetsAttr().Get()
                        if off_raw is None:
                            continue
                        off_np = np.asarray(off_raw, dtype=np.float32)
                        idx_raw = bshape.GetPointIndicesAttr().Get()
                        idx_np = np.asarray(idx_raw, dtype=np.int32) if idx_raw is not None else None
                        if idx_np is not None and len(idx_np) == len(off_np):
                            if len(idx_np) == len(base_pts) and np.array_equal(idx_np, np.arange(len(base_pts), dtype=np.int32)):
                                bs_deltas.append((nm, None, off_np))
                            else:
                                bs_deltas.append((nm, idx_np, off_np))
                        elif len(off_np) == len(base_pts):
                            bs_deltas.append((nm, None, off_np))
            targets.append([anim, bs_names, mesh_geom, base_pts, bs_deltas, None])
        _EXPR_CACHE[key] = targets

    updated = 0
    for entry in targets:
        anim, bs_names, mesh_geom, base_pts, bs_deltas, prev = entry
        vec = [float(max(0.0, min(1.0, weights.get(name, 0.0)))) for name in bs_names]
        if prev is None or any(abs(a - b) > 1e-3 for a, b in zip(vec, prev)):
            if anim is not None:
                # Zero out LiveAnim blendShapeWeights when applying deltas directly to points
                # so Fabric never double-applies them if it ever activates native evaluation.
                out_w = [0.0] * len(vec) if (base_pts is not None and bs_deltas) else vec
                anim.GetBlendShapeWeightsAttr().Set(Vt.FloatArray(out_w))
            if mesh_geom is not None and base_pts is not None and bs_deltas:
                deformed = base_pts.copy()
                for nm, idx_np, off_np in bs_deltas:
                    w = float(max(0.0, min(1.0, weights.get(nm, 0.0))))
                    if w <= 1e-4:
                        continue
                    if idx_np is None:
                        deformed += w * off_np
                    else:
                        deformed[idx_np] += w * off_np
                mesh_geom.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(deformed, dtype=np.float32)))
            entry[5] = vec
        updated += 1
    return updated


class _AsyncVramSampler:
    """Non-blocking background GPU VRAM sampler (eliminates 35–80 ms render hitches)."""

    def __init__(self, interval_s: float = 2.0) -> None:
        self._val: float = -1.0
        self._interval = interval_s
        self._started = False

    def _poll_once(self) -> float:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip().splitlines()[0]
            return float(out)
        except Exception:
            return -1.0

    def _loop(self) -> None:
        while True:
            self._val = self._poll_once()
            time.sleep(self._interval)

    def get(self) -> float:
        if not self._started:
            self._started = True
            self._val = self._poll_once()
            threading.Thread(target=self._loop, daemon=True).start()
        return self._val


_VRAM_SAMPLER = _AsyncVramSampler()


def _gpu_vram_used_mb() -> float:
    return _VRAM_SAMPLER.get()


def _apply_character_materials(stage):
    """Use the same reversible material stack in the viewer, rollouts and snapshots."""
    from sanctuary.eye_material_overrides import apply_coat_material_overrides, apply_eye_material_overrides
    from sanctuary.fur_material_overrides import apply_fur_material_overrides

    fur = apply_fur_material_overrides(stage)
    eyes = apply_eye_material_overrides(stage)
    coat = apply_coat_material_overrides(stage)
    return fur, eyes, coat


def _configure_rtx_settings(settings) -> None:
    """Enable cutout opacity, crisp water reflections/refraction, DLSS Quality & distance fog."""
    settings.set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
    settings.set_bool("/rtx/indirectDiffuse/enabled", True)
    settings.set_bool("/rtx/reflections/enabled", True)
    settings.set_int("/rtx/reflections/maxReflectionBounces", 2)
    settings.set_float("/rtx/reflections/maxRoughness", 0.35)
    settings.set_bool("/rtx/translucency/enabled", True)
    settings.set_int("/rtx/translucency/maxRefractionBounces", 2)
    settings.set_bool("/rtx/translucency/reflectAtAllBounce", True)
    # Explicitly activate DLSS (aa/op=3) + Quality mode (execMode=2)
    settings.set_int("/rtx/post/aa/op", 3)
    settings.set_int("/rtx/post/dlss/execMode", 2)
    settings.set_bool("/rtx/fog/enabled", True)
    settings.set_float("/rtx/fog/fogStartDist", 24.0)
    settings.set_float("/rtx/fog/fogEndDist", 90.0)
    settings.set_float("/rtx/fog/fogColorIntensity", 0.16)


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
        self.water_mdl_prim = stage.GetPrimAtPath("/World/Looks/StreamWater/Shader")
        self.water_xform_prim = stage.GetPrimAtPath("/World/Looks/StreamWater/TexTransform")
        self.water_mesh_prim = stage.GetPrimAtPath("/World/Environment/Stream/WaterSurface")
        self.snow_prim = stage.GetPrimAtPath("/World/Sky/PrecipPoints")
        self.rain_prim = stage.GetPrimAtPath("/World/Sky/RainCurves")
        self.eave_drips_prim = stage.GetPrimAtPath("/World/Sky/EaveDrips")
        self.human_door_hinge = stage.GetPrimAtPath("/World/Cabin/HumanDoorHinge")
        self._human_door_deg = 0.0
        self._human_door_rot_op = None
        hleaf_prim = stage.GetPrimAtPath("/World/Cabin/HumanDoorLeaf")
        if hleaf_prim.IsValid():
            for op in UsdGeom.Xformable(hleaf_prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateZ:
                    self._human_door_rot_op = op
                    break

        # Cache tessellated WaterSurface base coordinates for fast NumPy wave+normal animation
        self._water_base_xy = None
        self._water_u_damp = None
        self._water_wake = None
        if self.water_mesh_prim.IsValid():
            wm = UsdGeom.Mesh(self.water_mesh_prim)
            pts0 = wm.GetPointsAttr().Get()
            if pts0 is not None and len(pts0) == 97 * 11:
                arr = np.array([[float(p[0]), float(p[1]), float(p[2])] for p in pts0], dtype=np.float32)
                self._water_base_xy = arr[:, :2].copy()
                # Lateral damping -> 0 at bank edges so mesh stays seamlessly pinned to shoreline
                u_norm = np.linspace(-1.0, 1.0, 11, dtype=np.float32)[None, :]
                damp = np.clip(1.0 - (u_norm ** 2), 0.0, 1.0)
                self._water_u_damp = np.repeat(damp, 97, axis=0).reshape(-1)
                # Static subtle V-wake envelope downstream of the 4 stepping stones
                from sanctuary.scene_builder import _stream_x
                wake = np.zeros(arr.shape[0], dtype=np.float32)
                for sy, lo in ((-0.25, -0.18), (0.18, 0.16), (0.60, -0.14), (1.02, 0.15)):
                    stx = _stream_x(sy) + lo
                    dx = arr[:, 0] - stx
                    dy = arr[:, 1] - sy  # downstream is -y
                    behind = np.exp(-((dy + 0.35) ** 2) / 0.22) * (dy < 0.08)
                    v_arm = np.exp(-((np.abs(dx) - np.maximum(0.0, -dy) * 0.42) ** 2) / 0.012)
                    wake += 0.0045 * behind * v_arm
                self._water_wake = wake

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

        # Living hearth flames & rising sparks
        self.fire_cards = []
        for fi in range(6):
            fp = stage.GetPrimAtPath(f"/World/Cabin/Hearth/FireCard_{fi}")
            if fp.IsValid():
                ops = UsdGeom.Xformable(fp).GetOrderedXformOps()
                rot_op = ops[1] if len(ops) >= 2 else None
                sc_op = ops[2] if len(ops) >= 3 else None
                base_yaw = float(rot_op.Get()) if (rot_op and rot_op.Get() is not None) else 0.0
                self.fire_cards.append((rot_op, sc_op, base_yaw))

        self.embers = []
        for ei in range(10):
            ep = stage.GetPrimAtPath(f"/World/Cabin/Hearth/Ember_{ei}")
            if ep.IsValid():
                ops = UsdGeom.Xformable(ep).GetOrderedXformOps()
                if ops:
                    bp = ops[0].Get()
                    self.embers.append((ops[0], (float(bp[0]), float(bp[1]), float(bp[2]))))

        # Delicate rising chimney smoke puffs
        self.smoke_puffs = []
        for pi in range(6):
            sp = stage.GetPrimAtPath(f"/World/Cabin/Hearth/ChimneySmoke/Puff_{pi}")
            if sp.IsValid():
                ops = UsdGeom.Xformable(sp).GetOrderedXformOps()
                if len(ops) >= 2:
                    self.smoke_puffs.append((ops[0], ops[1]))

        # Micro-fauna handles
        self.butterflies = []
        for bi in range(5):
            bp = stage.GetPrimAtPath(f"/World/Fauna/Butterfly_{bi}")
            if bp.IsValid():
                ops = UsdGeom.Xformable(bp).GetOrderedXformOps()
                lp = stage.GetPrimAtPath(f"/World/Fauna/Butterfly_{bi}/Wing_L")
                rp = stage.GetPrimAtPath(f"/World/Fauna/Butterfly_{bi}/Wing_R")
                l_rot = UsdGeom.Xformable(lp).GetOrderedXformOps()[0] if lp.IsValid() else None
                r_rot = UsdGeom.Xformable(rp).GetOrderedXformOps()[0] if rp.IsValid() else None
                if len(ops) >= 2:
                    bpos = ops[0].Get()
                    self.butterflies.append((bp, ops[0], ops[1], l_rot, r_rot, (float(bpos[0]), float(bpos[1]), float(bpos[2]))))

        self.dragonflies = []
        for di in range(2):
            dp = stage.GetPrimAtPath(f"/World/Fauna/Dragonfly_{di}")
            if dp.IsValid():
                ops = UsdGeom.Xformable(dp).GetOrderedXformOps()
                if len(ops) >= 2:
                    dpos = ops[0].Get()
                    self.dragonflies.append((dp, ops[0], ops[1], float(dpos[1])))

        self.beetles = []
        for bi in range(6):
            btp = stage.GetPrimAtPath(f"/World/Fauna/BarkBeetle_{bi}")
            if btp.IsValid():
                ops = UsdGeom.Xformable(btp).GetOrderedXformOps()
                if ops:
                    bpos = ops[0].Get()
                    self.beetles.append((btp, ops[0], (float(bpos[0]), float(bpos[1]), float(bpos[2]))))

        self.fireflies_prim = stage.GetPrimAtPath("/World/Fauna/Fireflies")
        self._firefly_base = [
            (
                1.6 + 2.8 * math.cos(k * 2.399),
                0.2 + 3.2 * math.sin(k * 1.713),
                0.55 + 1.35 * ((k * 37) % 13) / 12.0,
            )
            for k in range(24)
        ]

        # Phased canopy wind-sway (cache RotateX ops on boughs & crowns)
        self.canopy_sway = []
        for prim in stage.Traverse():
            pstr = str(prim.GetPath())
            if not pstr.startswith("/World/Trees/"):
                continue
            pname = prim.GetName()
            if pname.startswith("CanopyBough_") or pname.startswith("CanopyCrown_"):
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeRotateX:
                        base_rx = float(op.Get()) if op.Get() is not None else 0.0
                        self.canopy_sway.append((op, base_rx))
                        break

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
                    prim.GetName(),
                    UsdShade.Shader(pbr_p),
                    UsdShade.Shader(alb_p) if alb_p.IsValid() else None,
                    UsdShade.Shader(rgh_p) if rgh_p.IsValid() else None,
                    base_a_v,
                    base_r_v,
                ))

        self.lantern_glow_prim = stage.GetPrimAtPath("/World/Looks/LanternGlow/PreviewSurface")
        self.rain_puddles = [
            stage.GetPrimAtPath(f"/World/Environment/RainPuddle_{i}")
            for i in range(4)
            if stage.GetPrimAtPath(f"/World/Environment/RainPuddle_{i}").IsValid()
        ]
        # Dirty-tracking caches (zero redundant Hydra writes!)
        self._vis_cache: dict[str, bool] = {}
        self._last_sky_regime: str = ""
        self._last_phase: float = -999.0
        self._last_weather: str = ""
        self._last_wetness: float = -999.0
        self._last_frost: float = -999.0
        self._rain_topo_ready = False
        self._drip_topo_ready = False
        self._snow_widths_ready = False
        self._cam_pos = VISITOR_CAM_POS.copy()
        self._skip_water_mesh = False
        self._rain_max_quads = 1400
        self._drip_max_quads = 48

        self.hdris = {
            "day": str(DL_DIR / "hdris" / "epping_forest_01" / "epping_forest_01_2k.hdr"),
            "sunset": str(DL_DIR / "hdris" / "belfast_sunset_puresky" / "belfast_sunset_puresky_2k.hdr"),
            "night": str(DL_DIR / "hdris" / "dikhololo_night" / "dikhololo_night_2k.hdr"),
        }

        # Pre-author fixed quad topology once for RainCurves & EaveDrips (eliminates per-frame BLAS rebuilds!)
        from pxr import Vt  # type: ignore[import-not-found]
        if self.rain_prim.IsValid():
            rm = UsdGeom.Mesh(self.rain_prim)
            rc = np.full(self._rain_max_quads, 4, dtype=np.int32)
            ri = np.arange(self._rain_max_quads * 4, dtype=np.int32)
            rp_init = np.zeros((self._rain_max_quads * 4, 3), dtype=np.float32)
            rp_init[:, 2] = -10.0
            rm.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(rc))
            rm.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(ri))
            rm.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(rp_init))
            self._rain_topo_ready = True
        if self.eave_drips_prim.IsValid():
            dm = UsdGeom.Mesh(self.eave_drips_prim)
            dc = np.full(self._drip_max_quads, 4, dtype=np.int32)
            di = np.arange(self._drip_max_quads * 4, dtype=np.int32)
            dp_init = np.zeros((self._drip_max_quads * 4, 3), dtype=np.float32)
            dp_init[:, 2] = -10.0
            dm.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(dc))
            dm.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(di))
            dm.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(dp_init))
            self._drip_topo_ready = True

        # Pre-cache static constants used by apply()
        from sanctuary.env_sensors import lagarde_wetness_factors
        from sanctuary.scene_builder import _stream_x
        self._lagarde_wetness_factors = lagarde_wetness_factors
        self._stream_x = _stream_x

    def _set_visible(self, prim, key: str, visible: bool) -> None:
        if not prim.IsValid():
            return
        if self._vis_cache.get(key) is visible:
            return
        self._vis_cache[key] = visible
        from pxr import UsdGeom  # type: ignore[import-not-found]
        im = UsdGeom.Imageable(prim)
        if visible:
            im.MakeVisible()
        else:
            im.MakeInvisible()

    def apply(self, weather, outdoor_wetness: float, tick: int, *, step_precip: bool = True, cam_pos: np.ndarray | None = None, inside_cabin_cam: bool = False) -> None:
        from pxr import Gf, UsdGeom, UsdLux, UsdShade, Vt  # type: ignore[import-not-found]

        if cam_pos is not None:
            self._cam_pos = np.asarray(cam_pos, dtype=np.float32)
        self._skip_water_mesh = bool(inside_cabin_cam)

        # Continuous circadian sun & moon arc (dirty-gated when phase barely moved!)
        sky_regime = "day" if weather.sun_elev > 0.28 else ("sunset" if weather.sun_elev > -0.05 else "night")
        sky_dirty = (
            sky_regime != self._last_sky_regime
            or weather.weather != self._last_weather
            or abs(float(weather.phase) - self._last_phase) > 5e-4
        )
        az_deg = (360.0 * weather.phase - 90.0) % 360.0
        raw_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, weather.sun_elev))))
        sun_elev_active = max(8.0, raw_elev_deg)
        if sky_dirty:
            self._last_phase = float(weather.phase)
            self._last_weather = str(weather.weather)
            # As the clear sun moves overhead, shift part of the direct light
            # into sky fill to keep recessed eyes and muzzles out of deep shade.
            # Ease in above the day boundary and preserve cloudy/low sun settings.
            high_sun = min(1.0, max(0.0, (weather.sun_elev - 0.28) / 0.72))
            fill = high_sun * high_sun * (3.0 - 2.0 * high_sun) if weather.weather == "clear" else 0.0
            if self.sun_prim.IsValid():
                sl = UsdLux.DistantLight(self.sun_prim)
                if weather.sun_elev > 0.28:
                    sun_int = weather.sun_elev * (3600.0 - 450.0 * fill)
                    sun_int *= 1.0 if weather.weather == "clear" else 0.28
                    sun_ang = 2.2 + 1.5 * fill if weather.weather == "clear" else 10.0
                elif weather.sun_elev > -0.05:
                    sun_int = max(0.0, (weather.sun_elev + 0.05) / 0.33) * 2800.0
                    sun_ang = 4.2 if weather.weather == "clear" else 11.0
                else:
                    sun_int = 0.0
                    sun_ang = 1.6
                sl.GetIntensityAttr().Set(float(sun_int))
                sl.GetAngleAttr().Set(float(sun_ang))
                sl.GetColorTemperatureAttr().Set(float(weather.cct_kelvin))
                if weather.sun_elev < 0.24:
                    sl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.58, 0.28))
                elif weather.weather != "clear":
                    sl.GetColorAttr().Set(Gf.Vec3f(0.84, 0.90, 1.0))
                else:
                    sl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.95, 0.86))
                if len(self._sun_ops) >= 2:
                    self._sun_ops[0].Set(float(az_deg))
                    self._sun_ops[1].Set(float(90.0 - sun_elev_active))

            moon_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, weather.moon_elev))))
            if self.moon_prim.IsValid():
                ml = UsdLux.DistantLight(self.moon_prim)
                # Balanced moonlit night (680 so trees, fence, Caregiver & Momo read clearly!)
                moon_factor = max(0.32, weather.moon_elev) if weather.sun_elev < 0.0 else max(0.0, weather.moon_elev)
                ml.GetIntensityAttr().Set(float(moon_factor * 680.0))
                ml.GetAngleAttr().Set(3.0)
                ml.GetColorAttr().Set(Gf.Vec3f(0.62, 0.78, 1.0))
                if len(self._moon_ops) >= 2:
                    self._moon_ops[0].Set(float((az_deg + 180.0) % 360.0))
                    self._moon_ops[1].Set(float(90.0 - max(18.0, moon_elev_deg)))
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
                    self._set_visible(self.moon_orb, "moon_orb", True)
                else:
                    self._set_visible(self.moon_orb, "moon_orb", False)

            if self.dome_prim.IsValid():
                dl = UsdLux.DomeLight(self.dome_prim)
                if sky_regime != self._last_sky_regime:
                    dl.GetTextureFileAttr().Set(self.hdris[sky_regime])
                    self._last_sky_regime = sky_regime
                if sky_regime == "day":
                    if weather.weather == "clear":
                        dl.GetIntensityAttr().Set(float(1650.0 + 450.0 * fill))
                        dl.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
                        self.settings.set_float("/rtx/fog/fogColorIntensity", 0.14)
                    else:
                        dl.GetIntensityAttr().Set(850.0)
                        dl.GetColorAttr().Set(Gf.Vec3f(0.76, 0.82, 0.92))
                        self.settings.set_float("/rtx/fog/fogColorIntensity", 0.28)
                    if self._dome_ops:
                        self._dome_ops[0].Set(0.0)
                elif sky_regime == "sunset":
                    dl.GetIntensityAttr().Set(1600.0)
                    dl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.86, 0.72))
                    self.settings.set_float("/rtx/fog/fogColorIntensity", 0.24)
                    if self._dome_ops:
                        self._dome_ops[0].Set(float((az_deg + 45.0) % 360.0))
                else:
                    # Moonlit indigo night sky (380 so outdoor silhouettes stay legible while hearth/lantern pop!)
                    dl.GetIntensityAttr().Set(380.0)
                    dl.GetColorAttr().Set(Gf.Vec3f(0.42, 0.56, 0.90))
                    self.settings.set_float("/rtx/fog/fogColorIntensity", 0.10)
                    if self._dome_ops:
                        self._dome_ops[0].Set(float((az_deg + 90.0) % 360.0))

            self._set_visible(self.star_dome, "star_dome", bool(weather.star_alpha > 0.12))

            # Visible PorchLantern inner glass glow at dusk/night!
            if self.lantern_glow_prim.IsValid():
                em_in = UsdShade.Shader(self.lantern_glow_prim).GetInput("emissiveColor")
                if em_in:
                    if sky_regime == "day":
                        em_in.Set(Gf.Vec3f(0.08, 0.04, 0.01))
                    elif sky_regime == "sunset":
                        em_in.Set(Gf.Vec3f(2.4, 1.15, 0.28))
                    else:
                        em_in.Set(Gf.Vec3f(4.8, 2.35, 0.55))

        # Hearth fire & Porch lantern flicker (Day=gentle 5k vs Night=cozy 32k!)
        flicker = 1.0 + 0.14 * math.sin(tick * 0.45) + 0.07 * math.sin(tick * 1.13)
        if self.hearth_light.IsValid():
            h_base = 8000.0 if weather.sun_elev > 0.20 else (20000.0 if weather.sun_elev > -0.05 else 34000.0)
            hl = UsdLux.SphereLight(self.hearth_light)
            hl.GetIntensityAttr().Set(h_base * flicker)
            if sky_dirty:
                hl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.72, 0.42))
                hl.GetColorTemperatureAttr().Set(2850.0)
        if self.lantern_light.IsValid():
            l_flicker = 1.0 + 0.08 * math.sin(tick * 0.72 + 1.1)
            base_l = 120.0 if weather.sun_elev > 0.28 else (85000.0 if weather.sun_elev > -0.05 else 210000.0)
            l_sp = UsdLux.SphereLight(self.lantern_light)
            l_sp.GetIntensityAttr().Set(base_l * l_flicker)
            if sky_dirty:
                l_sp.GetColorTemperatureAttr().Set(2300.0)

        # Dual role for existing 3 RectLights: bright airy sky bounce in Day vs warm hearth ceiling bounce at Night!
        for fill_prim, base_int, tag in self.daylight_fills:
            if not fill_prim.IsValid():
                continue
            rl = UsdLux.RectLight(fill_prim)
            if weather.sun_elev > 0.28:
                if sky_dirty:
                    scale, col = (1.35, (0.88, 0.94, 1.0)) if weather.weather == "clear" else (0.72, (0.84, 0.90, 1.0))
                    rl.GetIntensityAttr().Set(base_int * scale)
                    rl.GetColorAttr().Set(Gf.Vec3f(*col))
            elif weather.sun_elev > -0.05:
                if sky_dirty:
                    rl.GetIntensityAttr().Set(base_int * 0.45)
                    rl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.74, 0.48))
            else:
                if tag in ("south", "north"):
                    rl.GetIntensityAttr().Set(3200.0 * flicker)
                    if sky_dirty:
                        rl.GetColorAttr().Set(Gf.Vec3f(1.0, 0.64, 0.32))
                elif sky_dirty:
                    rl.GetIntensityAttr().Set(650.0)
                    rl.GetColorAttr().Set(Gf.Vec3f(0.56, 0.74, 1.0))

        # Real-time flowing stream (MDL normal scroll every tick; mesh vertices decimated to 15-20 Hz)
        if self.water_mdl_prim.IsValid():
            tr_in = UsdShade.Shader(self.water_mdl_prim).GetInput("texture_translate")
            if tr_in:
                tr_in.Set(Gf.Vec2f(0.03 * math.sin(tick * 0.12), -0.018 * tick))
        elif self.water_xform_prim.IsValid():
            tx = UsdShade.Shader(self.water_xform_prim).GetInput("translation")
            if tx:
                tx.Set(Gf.Vec2f(0.03 * math.sin(tick * 0.18), -0.022 * tick))

        if (
            self._water_base_xy is not None
            and self.water_mesh_prim.IsValid()
            and not self._skip_water_mesh
            and (tick % 2 == 0 or tick <= 12)
        ):
            xs = self._water_base_xy[:, 0]
            ys = self._water_base_xy[:, 1]
            t_w = float(tick) * 0.14
            p1 = 7.5 * ys + 2.8 * xs + t_w * 2.2
            p2 = 13.0 * ys - 5.4 * xs + t_w * 3.1
            p3 = 18.5 * ys + 8.2 * xs + t_w * 4.0
            a1, a2, a3 = 0.0040, 0.0026, 0.0016
            h = a1 * np.sin(p1) + a2 * np.sin(p2) + a3 * np.sin(p3)
            dzdx = a1 * 2.8 * np.cos(p1) - a2 * 5.4 * np.cos(p2) + a3 * 8.2 * np.cos(p3)
            dzdy = a1 * 7.5 * np.cos(p1) + a2 * 13.0 * np.cos(p2) + a3 * 18.5 * np.cos(p3)
            zs = -0.045 + self._water_u_damp * (h + self._water_wake)
            # Gentle slope multiplier (0.50 instead of 1.85) preserves crisp sky/tree Fresnel reflections!
            nx = -dzdx * self._water_u_damp * 0.50
            ny = -dzdy * self._water_u_damp * 0.50
            nz = np.ones_like(nx)
            inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
            nx *= inv_n
            ny *= inv_n
            nz *= inv_n
            pts_np = np.stack([xs, ys, zs], axis=-1).astype(np.float32)
            nrm_np = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
            wm = UsdGeom.Mesh(self.water_mesh_prim)
            wm.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts_np))
            wm.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(nrm_np))

        # Living hearth flames & rising embers
        for fi, (rot_op, sc_op, base_yaw) in enumerate(self.fire_cards):
            t_f = tick * 0.24 + fi * 1.17
            if sc_op is not None:
                sx = 1.0 + 0.07 * math.sin(t_f * 1.3)
                sz = 1.0 + 0.16 * math.sin(t_f * 1.7 + 0.5) - 0.04 * math.cos(t_f * 2.9)
                sc_op.Set(Gf.Vec3f(1.0, max(0.90, min(1.12, sx)), max(0.84, min(1.20, sz))))
            if rot_op is not None:
                rot_op.Set(float(base_yaw + 4.5 * math.sin(t_f * 0.9)))

        for ei, (t_op, (ex, ey, ez)) in enumerate(self.embers):
            cycle = ((ez - 0.46) + tick * (0.012 + (ei % 3) * 0.004)) % 0.44
            z_now = 0.46 + cycle
            swirl = 0.025 * math.sin(tick * 0.18 + ei * 1.7)
            t_op.Set(Gf.Vec3d(ex + swirl, ey + 0.022 * math.cos(tick * 0.15 + ei * 1.3), z_now))

        # Subtle rising chimney smoke wisps downwind (+x, +y)
        wind_drift = 0.16 + 0.14 * float(weather.wind_speed)
        for pi, (t_op, s_op) in enumerate(self.smoke_puffs):
            u = ((pi / 6.0) + tick * 0.012) % 1.0
            z_sm = 4.70 + u * 1.50
            x_sm = -5.12 + u * wind_drift * 1.8 + 0.04 * math.sin(tick * 0.09 + pi)
            y_sm = u * wind_drift * 0.9 + 0.04 * math.cos(tick * 0.08 + pi * 1.3)
            sc_sm = 0.80 + u * 1.05
            t_op.Set(Gf.Vec3d(x_sm, y_sm, z_sm))
            s_op.Set(Gf.Vec3f(sc_sm, sc_sm, sc_sm * 0.85))

        # Phased canopy wind-sway (decimated 2 ticks for calm motion + low overhead)
        if tick % 2 == 0 or tick <= 2:
            sway_amp = 1.2 + 2.6 * float(weather.wind_speed)
            for idx_c, (rx_op, base_rx) in enumerate(self.canopy_sway):
                rx_op.Set(float(base_rx + sway_amp * math.sin(tick * 0.11 + idx_c * 0.85)))

        # Micro-fauna: day butterflies/dragonflies/beetles vs. dusk/night fireflies
        is_day_fauna = (weather.sun_elev > 0.05) and (weather.weather != "snow")
        for bi, (bp, t_op, r_op, l_rot, r_rot, (hx, hy, hz)) in enumerate(self.butterflies):
            if is_day_fauna:
                tt = tick * 0.065 + bi * 1.35
                bx = hx + 0.52 * math.sin(tt)
                by = hy + 0.44 * math.sin(2.0 * tt) * 0.5
                bz = hz + 0.16 * math.sin(tt * 2.4 + bi)
                vx = 0.52 * math.cos(tt)
                vy = 0.44 * math.cos(2.0 * tt)
                t_op.Set(Gf.Vec3d(bx, by, bz))
                r_op.Set(float(math.degrees(math.atan2(vy, vx)) - 90.0))
                flap = 46.0 * math.sin(tick * 1.15 + bi * 0.9)
                if l_rot is not None:
                    l_rot.Set(float(-flap))
                if r_rot is not None:
                    r_rot.Set(float(flap))
            self._set_visible(bp, f"bf_{bi}", is_day_fauna)

        for di, (dp, t_op, r_op, base_y) in enumerate(self.dragonflies):
            if is_day_fauna:
                tt = tick * 0.09 + di * 2.2
                dy = base_y + 0.85 * math.sin(tt)
                dx = self._stream_x(dy) + 0.24 * math.sin(tt * 2.1)
                dz = 0.42 + di * 0.12 + 0.08 * math.cos(tt * 3.0)
                t_op.Set(Gf.Vec3d(dx, dy, dz))
                r_op.Set(float(180.0 if math.cos(tt) < 0 else 0.0))
            self._set_visible(dp, f"df_{di}", is_day_fauna)

        for bi, (btp, t_op, (bx, by, bz)) in enumerate(self.beetles):
            if is_day_fauna:
                crawl = 0.025 * math.sin(tick * 0.04 + bi * 1.1)
                t_op.Set(Gf.Vec3d(bx, by, bz + crawl))
            self._set_visible(btp, f"bt_{bi}", is_day_fauna)

        if self.fireflies_prim.IsValid():
            is_fireflies = (weather.sun_elev < 0.08) and (weather.weather != "snow")
            if is_fireflies:
                ks = np.arange(len(self._firefly_base), dtype=np.float32)
                base_ff = np.asarray(self._firefly_base, dtype=np.float32)
                ff_np = np.empty_like(base_ff)
                ff_np[:, 0] = base_ff[:, 0] + 0.28 * np.sin(tick * 0.07 + ks * 0.9)
                ff_np[:, 1] = base_ff[:, 1] + 0.28 * np.cos(tick * 0.06 + ks * 1.1)
                ff_np[:, 2] = base_ff[:, 2] + 0.14 * np.sin(tick * 0.11 + ks * 1.7)
                UsdGeom.Points(self.fireflies_prim).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(ff_np))
            self._set_visible(self.fireflies_prim, "fireflies", is_fireflies)

        # Snow-cover frost tint vs. REAL Lagarde porous rain wetness (dirty-gated!)
        if weather.weather == "snow" and weather.precip_intensity > 0.01:
            frost = min(1.0, float(weather.precip_intensity) * 0.85)
            if abs(frost - self._last_frost) > 5e-3 or self._last_wetness >= -100.0:
                self._last_frost = frost
                self._last_wetness = -999.0
                for _mname, pbr_sh, alb_sh, rgh_sh, base_a, base_r in self.wet_entries:
                    if alb_sh is not None:
                        sc_in = alb_sh.GetInput("scale")
                        if sc_in:
                            sc_in.Set(Gf.Vec4f(
                                min(1.45, base_a[0] * (1.0 + 0.12 * frost)),
                                min(1.45, base_a[1] * (1.0 + 0.15 * frost)),
                                min(1.45, base_a[2] * (1.0 + 0.22 * frost)),
                                1.0,
                            ))
                    if rgh_sh is not None:
                        rs_in = rgh_sh.GetInput("scale")
                        if rs_in:
                            r_eff = max(base_r, 0.88)
                            rs_in.Set(Gf.Vec4f(r_eff, r_eff, r_eff, 1.0))
                    cc_in = pbr_sh.GetInput("clearcoat")
                    if cc_in:
                        cc_in.Set(0.0)
            for idx_p, pud in enumerate(self.rain_puddles):
                self._set_visible(pud, f"puddle_{idx_p}", False)
        else:
            w_clamped = max(0.0, min(1.0, float(outdoor_wetness)))
            if abs(w_clamped - self._last_wetness) > 5e-3 or self._last_frost >= -100.0:
                self._last_wetness = w_clamped
                self._last_frost = -999.0
                alb_m, rgh_m = self._lagarde_wetness_factors(w_clamped)
                cc_base = 0.78 * (w_clamped ** 1.3)
                cc_rgh_base = 0.04 + 0.12 * (1.0 - w_clamped)
                for mname, pbr_sh, alb_sh, rgh_sh, base_a, base_r in self.wet_entries:
                    is_soil = ("ForestFloor" in mname) or ("OuterWoodland" in mname) or ("Moss" in mname)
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
                            r_drop = 0.35 if is_soil else 0.68
                            r_eff = max(0.45 if is_soil else 0.22, base_r * (1.0 - r_drop * w_clamped))
                            rs_in.Set(Gf.Vec4f(r_eff, r_eff, r_eff, 1.0))
                    else:
                        r_in = pbr_sh.GetInput("roughness")
                        if r_in and not r_in.HasConnectedSource():
                            r_in.Set(float(max(0.08, min(1.0, 0.78 * rgh_m))))
                    cc_in = pbr_sh.GetInput("clearcoat")
                    if cc_in:
                        # Cap clearcoat on porous soil so yard turns damp matte loam, not mirror ice!
                        cc_in.Set(float(min(0.12, 0.14 * w_clamped) if is_soil else cc_base))
                    ccr_in = pbr_sh.GetInput("clearcoatRoughness")
                    if ccr_in:
                        ccr_in.Set(float(0.28 if is_soil else cc_rgh_base))
            show_puddles = w_clamped > 0.35
            for idx_p, pud in enumerate(self.rain_puddles):
                self._set_visible(pud, f"puddle_{idx_p}", show_puddles)

        # Eave rain drips & downspout stream (vectorized NumPy, fixed topology — zero BLAS rebuilds!)
        if self.eave_drips_prim.IsValid() and self._drip_topo_ready:
            if weather.weather == "rain" and weather.precip_intensity > 0.05:
                d_np = np.zeros((self._drip_max_quads, 4, 3), dtype=np.float32)
                d_np[:, :, 2] = -10.0
                hw = 0.0014
                # 22 drops along each eave (-1.02, -5.96) = 44 quads
                ks = np.arange(22, dtype=np.float32)
                ys_d = -2.80 + 5.60 * (ks / 21.0)
                ph_d = np.mod(ks * 0.37 + tick * 0.19, 1.0)
                zt = 2.40 - ph_d * 2.15
                zb = np.maximum(0.05, zt - 0.18)
                for side_i, eave_x in enumerate((-1.02, -5.96)):
                    s0, s1 = side_i * 22, (side_i + 1) * 22
                    d_np[s0:s1, 0, :] = np.stack([np.full(22, eave_x - hw), ys_d, zb], axis=-1)
                    d_np[s0:s1, 1, :] = np.stack([np.full(22, eave_x + hw), ys_d, zb], axis=-1)
                    d_np[s0:s1, 2, :] = np.stack([np.full(22, eave_x + hw), ys_d, zt], axis=-1)
                    d_np[s0:s1, 3, :] = np.stack([np.full(22, eave_x - hw), ys_d, zt], axis=-1)
                # 4 drops from Downspout directly into Bucket_0
                kd = np.arange(4, dtype=np.float32)
                pd_ = np.mod(kd * 0.25 + tick * 0.28, 1.0)
                ztd = 0.40 - pd_ * 0.20
                zbd = np.maximum(0.14, ztd - 0.12)
                d_np[44:48, 0, :] = np.stack([np.full(4, -0.853), np.full(4, -1.88), zbd], axis=-1)
                d_np[44:48, 1, :] = np.stack([np.full(4, -0.847), np.full(4, -1.88), zbd], axis=-1)
                d_np[44:48, 2, :] = np.stack([np.full(4, -0.847), np.full(4, -1.88), ztd], axis=-1)
                d_np[44:48, 3, :] = np.stack([np.full(4, -0.853), np.full(4, -1.88), ztd], axis=-1)
                UsdGeom.Mesh(self.eave_drips_prim).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(d_np.reshape(-1, 3)))
                self._set_visible(self.eave_drips_prim, "eave_drips", True)
            else:
                self._set_visible(self.eave_drips_prim, "eave_drips", False)

        # Precipitation: vectorized thin translucent rain streaks (fixed topology!) & snow points
        if weather.weather == "rain" and weather.precip_intensity > 0.01:
            pts = self.sensors.step_precipitation(weather, dt=0.04) if step_precip else self.sensors.precip_pos
            in_cab = (pts[:, 0] >= -5.98) & (pts[:, 0] <= -1.02) & (pts[:, 1] >= -2.98) & (pts[:, 1] <= 2.98) & (pts[:, 2] <= 3.62)
            # Exclude drops closer than 2.0 m to camera (kills thick foreground plastic icicles!)
            d2_cam = np.sum((pts - self._cam_pos[None, :]) ** 2, axis=1)
            ext = pts[(~in_cab) & (d2_cam > 4.0)][: self._rain_max_quads]
            if self.rain_prim.IsValid() and self._rain_topo_ready:
                r_np = np.zeros((self._rain_max_quads, 4, 3), dtype=np.float32)
                r_np[:, :, 2] = -10.0
                n_ext = len(ext)
                if n_ext > 0:
                    sx_r = np.float32(-0.024 * weather.wind_speed)
                    sy_r = np.float32(-0.048 * weather.wind_speed)
                    sz_r = np.float32(0.24)
                    hw = np.float32(0.0008)
                    ex = ext[:, 0]
                    ey = ext[:, 1]
                    ez = ext[:, 2]
                    r_np[:n_ext, 0, 0] = ex - hw
                    r_np[:n_ext, 0, 1] = ey - hw
                    r_np[:n_ext, 0, 2] = ez
                    r_np[:n_ext, 1, 0] = ex + hw
                    r_np[:n_ext, 1, 1] = ey + hw
                    r_np[:n_ext, 1, 2] = ez
                    r_np[:n_ext, 2, 0] = ex + sx_r + hw
                    r_np[:n_ext, 2, 1] = ey + sy_r + hw
                    r_np[:n_ext, 2, 2] = ez + sz_r
                    r_np[:n_ext, 3, 0] = ex + sx_r - hw
                    r_np[:n_ext, 3, 1] = ey + sy_r - hw
                    r_np[:n_ext, 3, 2] = ez + sz_r
                UsdGeom.Mesh(self.rain_prim).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(r_np.reshape(-1, 3)))
                self._set_visible(self.rain_prim, "rain", True)
            self._set_visible(self.snow_prim, "snow", False)
        elif weather.weather == "snow" and weather.precip_intensity > 0.01:
            pts = self.sensors.step_precipitation(weather, dt=0.04) if step_precip else self.sensors.precip_pos
            in_cab = (pts[:, 0] >= -5.98) & (pts[:, 0] <= -1.02) & (pts[:, 1] >= -2.98) & (pts[:, 1] <= 2.98) & (pts[:, 2] <= 3.62)
            d2_cam = np.sum((pts - self._cam_pos[None, :]) ** 2, axis=1)
            ext = pts[(~in_cab) & (d2_cam > 1.35)][:1400]
            if self.snow_prim.IsValid():
                pp = UsdGeom.Points(self.snow_prim)
                pp.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(ext, dtype=np.float32)))
                if not self._snow_widths_ready or len(ext) != 1400:
                    pp.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(np.full(len(ext), 0.0055, dtype=np.float32)))
                    self._snow_widths_ready = len(ext) == 1400
                self._set_visible(self.snow_prim, "snow", True)
            self._set_visible(self.rain_prim, "rain", False)
        else:
            self._set_visible(self.snow_prim, "snow", False)
            self._set_visible(self.rain_prim, "rain", False)


    def set_human_door(self, open_frac: float) -> None:
        # Rotating +Y door leaf by +82 deg around +Z swings it cleanly INWARD (-X) into the cabin!
        target_deg = max(0.0, min(1.0, float(open_frac))) * 82.0
        self._human_door_deg += (target_deg - self._human_door_deg) * 0.35
        if abs(target_deg - self._human_door_deg) < 0.25:
            self._human_door_deg = target_deg
        if self._human_door_rot_op is not None:
            self._human_door_rot_op.Set(float(self._human_door_deg))
        if self.human_door_hinge.IsValid():
            attr = self.human_door_hinge.GetAttribute("drive:angular:physics:targetPosition")
            if attr:
                attr.Set(float(self._human_door_deg))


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
    _apply_character_materials(stage)

    sensors = SanctuaryEnvSensors(usdc_path)
    env_rig = _EnvironmentRig(stage, sensors, settings)

    # Pose marmosets into authentic crouched quadrupedal/perch postures for showcase renders!
    from sanctuary.primate_motor import PrimateMotorController
    from sanctuary.usd_skel_driver import UsdSkelTroopDriver
    s3_driver = UsdSkelTroopDriver(stage)
    s3_ctrls = {name: PrimateMotorController(phase_offset=0.25 * idx) for idx, name in enumerate(TROOP_NAMES)}
    for name in TROOP_NAMES:
        spd = 0.28 if name in ("pip", "kiki") else 0.0
        ds = s3_ctrls[name].step(fwd_speed=spd, perched=(name == "luna"), dt=0.06)
        s3_driver.apply_pose(name, ds, s3_ctrls[name].state.pelvis_dz, s3_ctrls[name].state.eye_local_xyz)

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

    stream_rp = rep.create.render_product("/World/Cameras/StreamShowcaseCam", (960, 540))
    stream_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    stream_annot.attach([stream_rp])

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
                stream_img = read_rgb(stream_annot)
                Image.fromarray(stream_img).save(snapshot_dir / "sanctuary_stream.png")
                summary["renders"]["sanctuary_stream.png"] = {
                    "shape": list(stream_img.shape),
                    "mean": round(float(stream_img.mean()), 2),
                    "std": round(float(stream_img.std()), 2),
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
    _apply_character_materials(stage)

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
                leap_c = float(cmd.get("leap", 0.0))
                interact_c = float(cmd.get("interact", 0.0))
                climb_c = float(cmd.get("climb_vert", 0.0))
                call_c = str(cmd.get("call_cmd", ""))
                ag_prev = driver.agents[name]

                # 3) Single-writer pose output: authored Blender/USD clips when available, else procedural fallback!
                if name in driver._anim_ctrls:
                    beh = controllers[name].step_state_only(
                        fwd_speed=fwd,
                        strafe_speed=strafe,
                        head_dyaw=h_dyaw,
                        head_pitch=h_pitch,
                        z_fix_m=z_fix,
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
                        joint_deltas=None,
                        outdoor_temp_c=float(w.outdoor_temp_c),
                        coat_wet=float(coat_wet[idx]),
                        sun_elev=float(w.sun_elev),
                        leap=leap_c,
                        interact=interact_c,
                        climb_vert=climb_c,
                        call_cmd=call_c,
                        dt=dt,
                    )
                    sp3 = math.sqrt(sum(v * v for v in driver.agents[name].vel_xyz))
                    driver.step_agent_animation(
                        name,
                        behavior=beh,
                        speed_3d=sp3,
                        body_dyaw=b_dyaw,
                        head_yaw=controllers[name].state.head_yaw,
                        head_pitch=controllers[name].state.head_pitch,
                        head_cock=controllers[name].state.head_cock,
                        vergence_rad=controllers[name].state.vergence_rad,
                        perched=driver.agents[name].perched,
                        grooming_role=driver.agents[name].groom_role,
                        calling_kind=driver.agents[name].call_kind,
                        dt=dt,
                    )
                else:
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
                        outdoor_temp_c=float(w.outdoor_temp_c),
                        coat_wet=float(coat_wet[idx]),
                        sun_elev=float(w.sun_elev),
                        dt=dt,
                    )
                expr_w = neuromod_to_expression(da=da, ne=ne, serotonin=sero, pain=pain, hunger=hunger)
                apply_expression_weights(stage, f"/World/Troop/{name}", expr_w)

            driver.step_world_props(dt=dt)
            want_vis = snapshot_dir is not None and (tick in (0, max_ticks // 2, max_ticks - 1))
            want_cu = snapshot_dir is not None and (tick == max_ticks // 2)
            if want_cu:
                aim_closeup()
            try:
                vis_rp.hydra_texture.set_updates_enabled(bool(want_vis))
                cu_rp.hydra_texture.set_updates_enabled(bool(want_cu))
            except Exception:
                pass
            env = sensors.step(driver.positions_array(), driver.down_speeds_array(), coat_wet, body_temp, w, dt=dt)
            coat_wet = env["coat_wetness"]
            body_temp = env["body_temp_c"]

            app.update()
            eyes, mega = read_tiled_eyes()

            if want_vis:
                vis = read_rgb(vis_annot)
                Image.fromarray(vis).save(snapshot_dir / f"s4_frame_{tick:03d}.png")
                if tick == max_ticks - 1:
                    Image.fromarray(mega).save(snapshot_dir / f"s4_eyes_{tick:03d}.png")
            if want_cu:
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
                        "tactile_force": round(float(driver.agents[name].tactile_force), 3),
                        "tactile_yield": round(float(driver.agents[name].tactile_yield), 3),
                        "holding_load": round(float(driver.agents[name].holding_load), 3),
                        "grounded": bool(driver.agents[name].grounded),
                        "surface_tilt": [round(float(t), 4) for t in driver.agents[name].surface_tilt],
                        "audio_ego": driver.agents[name].audio_ego,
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


def _encode_jpeg_bytes(arr: np.ndarray, quality: int = 82) -> bytes:
    if _cv2 is not None:
        bgr = arr[:, :, ::-1]
        ok, buf = _cv2.imencode(".jpg", bgr, [int(_cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            return buf.tobytes()
    import io
    buf_io = io.BytesIO()
    Image.fromarray(arr).save(buf_io, format="JPEG", quality=quality)
    return buf_io.getvalue()


class _AsyncJpegEncoder:
    """1-slot drop-oldest background encoder keeping JPEG compression off the RTX thread."""

    def __init__(self, bridge) -> None:
        self._bridge = bridge
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: tuple[np.ndarray, np.ndarray, dict] | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, vis_rgb: np.ndarray, eyes: np.ndarray, telemetry: dict, *, encode_images: bool) -> None:
        if not encode_images:
            self._bridge.update_media(telemetry=telemetry)
            return
        with self._lock:
            self._pending = (vis_rgb, eyes, telemetry)
        self._event.set()

    def _run(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.5)
            self._event.clear()
            with self._lock:
                item = self._pending
                self._pending = None
            if item is None:
                continue
            vis_rgb, eyes, telemetry = item
            try:
                f_jpg = _encode_jpeg_bytes(vis_rgb, quality=90)
                e_jpg = _encode_jpeg_bytes(_stitch_eyes_strip(eyes), quality=88)
                self._bridge.update_media(frame_jpg=f_jpg, eyes_jpg=e_jpg, telemetry=telemetry)
            except Exception:
                self._bridge.update_media(telemetry=telemetry)

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)


def _stitch_eyes_strip(eyes: np.ndarray) -> np.ndarray:
    """Upscale 4x(L|R) 64x64 stereo eyes into a crisp 512x128 horizontal retina strip."""
    # Shape: (4, 2, 64, 64, 3) -> (64, 512, 3) -> nearest upscale 2x -> (128, 1024, 3)
    tiles = []
    for i in range(4):
        tiles.append(eyes[i, 0])
        tiles.append(eyes[i, 1])
    strip = np.concatenate(tiles, axis=1)
    return np.repeat(np.repeat(strip, 2, axis=0), 2, axis=1)


def run_s5_portal(
    usdc_path: Path,
    *,
    http_host: str = "0.0.0.0",
    http_port: int = 8767,
    tcp_host: str = "0.0.0.0",
    tcp_port: int = 9876,
    ready_file: Path | None = None,
) -> None:
    """Live interactive NVIDIA Isaac Sim 6.3 browser portal + concurrent TCP brain server."""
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
    from sanctuary.portal_server import PortalBridge, SanctuaryPortalHTTPServer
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
    _apply_character_materials(stage)

    sensors = SanctuaryEnvSensors(usdc_path)
    env_rig = _EnvironmentRig(stage, sensors, settings)
    driver = UsdSkelTroopDriver(stage)
    controllers = {
        name: PrimateMotorController(phase_offset=0.25 * idx)
        for idx, name in enumerate(TROOP_NAMES)
    }

    # Strictly 2 RenderProducts for lean VRAM & crisp live FPS!
    eye_cam_paths = [
        f"/World/Troop/{name}/eye_{side}_cam"
        for name in TROOP_NAMES
        for side in ("L", "R")
    ]
    eyes_rp = rep.create.render_product_tiled(
        cameras=eye_cam_paths,
        tile_resolution=(EYE_RES, EYE_RES),
    )
    eyes_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    eyes_annot.attach([eyes_rp])

    p_cam = UsdGeom.Camera.Define(stage, "/World/Cameras/PortalCam")
    p_cam.CreateFocalLengthAttr(22.0)
    p_cam.CreateHorizontalApertureAttr(36.0)
    p_cam.CreateVerticalApertureAttr(20.25)
    p_cam.CreateClippingRangeAttr(Gf.Vec2f(0.08, 140.0))
    p_xf = UsdGeom.Xformable(p_cam.GetPrim())
    p_t = p_xf.AddTranslateOp()
    p_o = p_xf.AddOrientOp()

    portal_rp = rep.create.render_product("/World/Cameras/PortalCam", (1920, 1080))
    portal_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    portal_annot.attach([portal_rp])

    def read_rgb(annot) -> np.ndarray:
        arr = annot.get_data()
        if arr is None or arr.size == 0:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        arr = np.asarray(arr, dtype=np.uint8)
        return arr[:, :, :3].copy() if arr.ndim == 3 and arr.shape[2] >= 3 else arr

    def read_tiled_eyes() -> np.ndarray:
        mega = read_rgb(eyes_annot)
        h, w = mega.shape[:2]
        cols = max(1, w // EYE_RES)
        rows = max(1, h // EYE_RES)
        if rows * cols >= 8 and h >= rows * EYE_RES and w >= cols * EYE_RES:
            tiles = (
                mega[: rows * EYE_RES, : cols * EYE_RES]
                .reshape(rows, EYE_RES, cols, EYE_RES, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(rows * cols, EYE_RES, EYE_RES, 3)[:8]
            )
            return tiles.reshape(4, 2, EYE_RES, EYE_RES, 3).copy()
        return np.zeros((4, 2, EYE_RES, EYE_RES, 3), dtype=np.uint8)

    def _aim_portal_cam(cam_p: Gf.Vec3d, tgt: Gf.Vec3d) -> None:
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
        p_t.Set(cam_p)
        p_o.Set(Gf.Quatf(float(q.GetReal()), *(float(c) for c in q.GetImaginary())))

    def _update_portal_cam(controls: dict, move_delta: tuple[float, float, float]) -> tuple[float, float, float]:
        mode = str(controls.get("camera_mode", "visitor"))
        yaw = float(controls.get("orbit_yaw", -0.65))
        pitch = max(0.08, min(1.38, float(controls.get("orbit_pitch", 0.34))))
        dist = max(0.85, min(18.0, float(controls.get("orbit_dist", 5.4))))
        tx, ty, tz = [float(c) for c in controls.get("target_xyz", [-0.95, 0.35, 0.80])]

        p_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 250.0))
        if mode == "avatar":
            p_cam.GetFocalLengthAttr().Set(20.0)
            c_pos, c_tgt = driver.caregiver_eye_pose()
            _aim_portal_cam(Gf.Vec3d(*c_pos), Gf.Vec3d(*c_tgt))
            return (float(c_pos[0]), float(c_pos[1]), float(c_pos[2]))
        elif mode == "avatar_3p":
            p_cam.GetFocalLengthAttr().Set(22.0)
            cg = driver.caregiver
            fx, fy = -math.sin(cg.yaw_rad), math.cos(cg.yaw_rad)
            rx, ry = math.cos(cg.yaw_rad), math.sin(cg.yaw_rad)
            cam_p = Gf.Vec3d(cg.x - 2.1 * fx + 0.35 * rx, cg.y - 2.1 * fy + 0.35 * ry, max(0.35, cg.z + cg.eye_height + 0.55))
            tgt_p = Gf.Vec3d(cg.x + 1.2 * fx, cg.y + 1.2 * fy, cg.z + cg.eye_height * 0.85)
            _aim_portal_cam(cam_p, tgt_p)
            return (float(cam_p[0]), float(cam_p[1]), float(cam_p[2]))
        elif mode in ("visitor", "orbit"):
            p_cam.GetFocalLengthAttr().Set(22.0)
            if mode == "visitor" and all(abs(m) < 1e-6 for m in move_delta) and controls.get("orbit_dirty", False) is False:
                _aim_portal_cam(Gf.Vec3d(3.25, -3.35, 2.20), Gf.Vec3d(-0.95, 0.35, 0.80))
                return (3.25, -3.35, 2.20)
            mx, my, mz = move_delta
            if abs(mx) > 1e-6 or abs(my) > 1e-6 or abs(mz) > 1e-6:
                fwd_x, fwd_y = -math.cos(yaw), -math.sin(yaw)
                rt_x, rt_y = -math.sin(yaw), math.cos(yaw)
                tx += fwd_x * my + rt_x * mx
                ty += fwd_y * my + rt_y * mx
                tz = max(0.15, min(6.0, tz + mz))
                bridge.set_target((tx, ty, tz))
            cx = tx + dist * math.cos(pitch) * math.cos(yaw)
            cy = ty + dist * math.cos(pitch) * math.sin(yaw)
            cz = max(0.25, tz + dist * math.sin(pitch))
            _aim_portal_cam(Gf.Vec3d(cx, cy, cz), Gf.Vec3d(tx, ty, tz))
            return (cx, cy, cz)
        elif mode == "cabin":
            p_cam.GetFocalLengthAttr().Set(22.0)
            _aim_portal_cam(Gf.Vec3d(-1.95, 1.55, 1.35), Gf.Vec3d(-4.75, -0.05, 0.45))
            return (-1.95, 1.55, 1.35)
        elif mode == "stream":
            p_cam.GetFocalLengthAttr().Set(22.0)
            _aim_portal_cam(Gf.Vec3d(5.45, -2.10, 1.42), Gf.Vec3d(3.65, 0.85, -0.05))
            return (5.45, -2.10, 1.42)
        elif mode in driver.agents:
            if str(controls.get("marmoset_pov", "3p")) == "1p":
                p_cam.GetFocalLengthAttr().Set(12.5)
                p_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.03, 250.0))
                m_pos, m_tgt = driver.marmoset_eye_pose(mode)
                _aim_portal_cam(Gf.Vec3d(*m_pos), Gf.Vec3d(*m_tgt))
                return (float(m_pos[0]), float(m_pos[1]), float(m_pos[2]))
            else:
                p_cam.GetFocalLengthAttr().Set(22.0)
                ag = driver.agents[mode]
                fd = max(0.75, min(4.0, dist * 0.28))
                cx = ag.x + fd * math.cos(pitch) * math.cos(yaw)
                cy = ag.y + fd * math.cos(pitch) * math.sin(yaw)
                cz = max(0.25, ag.z + 0.26 + fd * math.sin(pitch))
                _aim_portal_cam(Gf.Vec3d(cx, cy, cz), Gf.Vec3d(ag.x, ag.y, ag.z + 0.22))
                return (cx, cy, cz)
        else:
            p_cam.GetFocalLengthAttr().Set(22.0)
            _aim_portal_cam(Gf.Vec3d(3.25, -3.35, 2.20), Gf.Vec3d(-0.95, 0.35, 0.80))
            return (3.25, -3.35, 2.20)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(12):
        app.update()
    boot_s = round(time.perf_counter() - t_boot, 2)

    try:
        isaac_ver = importlib.metadata.version("isaacsim")
    except Exception:
        isaac_ver = "unknown"

    bridge = PortalBridge()
    http_server = SanctuaryPortalHTTPServer(bridge, host=http_host, port=http_port)
    jpeg_encoder = _AsyncJpegEncoder(bridge)

    req_q: queue.Queue = queue.Queue()

    def _enqueue(pkt: SanctuaryMotorPacket) -> SanctuaryObservation:
        res_q: queue.Queue = queue.Queue(maxsize=1)
        req_q.put((pkt, res_q))
        return res_q.get(timeout=30.0)

    tcp_server = TcpSanctuaryServer(_enqueue, host=tcp_host, port=tcp_port)

    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        ready_file.write_text(
            json.dumps(
                {
                    "http_host": http_host,
                    "http_port": http_server.port,
                    "tcp_host": tcp_host,
                    "tcp_port": tcp_server.port,
                    "boot_seconds": boot_s,
                }
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        f"[s5-portal] READY HTTP={http_host}:{http_server.port} TCP={tcp_host}:{tcp_server.port} (boot={boot_s}s)",
        flush=True,
    )

    coat_wet = np.zeros(4, dtype=np.float32)
    body_temp = np.full(4, 38.0, dtype=np.float32)
    outdoor_wet = 0.0
    dt = 0.06
    tick = 0
    phase = 0.45
    last_brain_ts = 0.0
    last_cmds: list[dict] = [{} for _ in TROOP_NAMES]
    last_fps_ts = time.perf_counter()
    last_phase_ts = time.perf_counter()
    fps_count = 0
    fps_ema = 0.0
    vram_mb = _gpu_vram_used_mb()
    last_env = sensors.step(
        driver.positions_array(),
        driver.down_speeds_array(),
        coat_wet,
        body_temp,
        circadian_weather_state(phase, weather_override="clear"),
        dt=0.05,
    )
    last_actions = {n: "IDLE" for n in TROOP_NAMES}

    try:
        while True:
            t_loop = time.perf_counter()
            controls = bridge.get_controls()
            move_delta = bridge.consume_move_delta()
            paused = bool(controls.get("paused", False))

            # True wall-clock day/night cycle (default 900 s = 15 real minutes per 24h!)
            now_phase_ts = time.perf_counter()
            dt_wall = max(0.0, min(0.5, now_phase_ts - last_phase_ts))
            last_phase_ts = now_phase_ts
            tod_mode = str(controls.get("time_of_day", "auto"))
            if tod_mode == "day":
                phase = 0.48
            elif tod_mode == "sunset":
                phase = 0.72
            elif tod_mode == "night":
                phase = 0.03
            elif tod_mode == "manual":
                phase = float(controls.get("time_phase", phase)) % 1.0
            elif not paused:
                day_len_s = max(30.0, float(controls.get("day_length_sec", 900.0)))
                phase = (phase + dt_wall / day_len_s) % 1.0

            w_mode = str(controls.get("weather_mode", "auto"))
            w_override = None if w_mode == "auto" else w_mode
            p_override = 0.85 if w_mode in ("rain", "snow") else (0.0 if w_mode == "clear" else None)
            base_out = 13.0 + 9.0 * (-math.cos(2.0 * math.pi * phase))
            if w_mode == "snow":
                t_override: float | None = min(1.0, base_out - 15.0)
            elif w_mode == "rain":
                t_override = base_out - 4.0
            else:
                t_override = None
            w = circadian_weather_state(
                phase,
                weather_override=w_override,
                precip_override=p_override,
                outdoor_temp_override=t_override,
            )

            if not paused:
                if w.weather == "rain":
                    outdoor_wet = min(1.0, outdoor_wet + 0.03)
                else:
                    outdoor_wet = max(0.0, outdoor_wet - 0.015)

            av = bridge.consume_avatar_input()
            driver.instinct_assist = float(bridge.instinct_assist)
            driver.step_caregiver(
                fwd_delta=float(av["fwd"]),
                strafe_delta=float(av["strafe"]),
                dyaw=float(av["dyaw"]),
                dpitch=float(av["dpitch"]),
                crouch=bool(av["crouch"]),
                trigger_wave=bool(av["wave"]),
                trigger_toss_fruit=bool(av.get("toss_fruit", False)),
                trigger_interact=bool(av.get("interact", False)),
                trigger_call_cue=bool(av.get("call_cue", False)),
                dt=dt,
            )
            door_open = bool(controls.get("human_door_open", False)) or bool(driver.caregiver_near_human_door)
            env_rig.set_human_door(1.0 if door_open else 0.0)
            driver.human_door_open = door_open
            hx, hy, hz = sensors.hearth_pos
            d2_cabin = (-3.15 - hx) ** 2 + (0.0 - hy) ** 2 + (0.35 - hz) ** 2
            hearth_cabin = 12.0 / (1.0 + 0.65 * d2_cabin)
            draft_cool = 2.4 * max(0.0, (22.0 - w.outdoor_temp_c) / 22.0) if door_open else 0.0
            indoor_temp_c = round(float(w.indoor_base_temp_c + hearth_cabin - draft_cool), 1)
            cam_pos = _update_portal_cam(controls, move_delta)
            env_rig.apply(
                w,
                outdoor_wet,
                tick=tick,
                step_precip=not paused,
                cam_pos=np.asarray(cam_pos, dtype=np.float32),
                inside_cabin_cam=(str(controls.get("camera_mode", "")) == "cabin"),
            )

            # Non-blocking brain TCP request servicing
            pkt = None
            res_q = None
            try:
                pkt, res_q = req_q.get_nowait()
                last_cmds = list(pkt.commands)
                last_brain_ts = time.perf_counter()
            except queue.Empty:
                pass

            brains_live = (time.perf_counter() - last_brain_ts) < 2.5 if last_brain_ts > 0.0 else False
            dt_sim = max(0.025, min(0.08, dt_wall)) if dt_wall > 1e-4 else 0.055

            if not paused:
                for idx, name in enumerate(TROOP_NAMES):
                    cmd = last_cmds[idx] if (brains_live and idx < len(last_cmds)) else {}
                    fwd = float(cmd.get("fwd", 0.0))
                    strafe = float(cmd.get("strafe", 0.0))
                    b_dyaw = float(cmd.get("body_dyaw", 0.0))
                    h_dyaw = float(cmd.get("head_dyaw", 0.0))
                    h_pitch = float(cmd.get("head_pitch", 0.0))
                    z_fix = float(cmd.get("z_fix", 1.2))
                    ne = float(cmd.get("ne", 0.22))
                    da = float(cmd.get("da", 0.0))
                    sero = float(cmd.get("serotonin", 0.3))
                    pain = float(cmd.get("pain", 0.0))
                    hunger = float(cmd.get("hunger", 0.3))
                    leap_c = float(cmd.get("leap", 0.0))
                    interact_c = float(cmd.get("interact", 0.0))
                    climb_c = float(cmd.get("climb_vert", 0.0))
                    call_c = str(cmd.get("call_cmd", ""))

                    # 1) Advance kinematics first (captures BOTH brain commands AND shelter instinct!)
                    ag_now = driver.step_agent(
                        name,
                        fwd=fwd,
                        strafe=strafe,
                        body_dyaw=b_dyaw,
                        head_yaw=controllers[name].state.head_yaw,
                        head_pitch=controllers[name].state.head_pitch,
                        vergence_rad=controllers[name].state.vergence_rad,
                        joint_deltas=None,
                        outdoor_temp_c=float(w.outdoor_temp_c),
                        coat_wet=float(coat_wet[idx]),
                        sun_elev=float(w.sun_elev),
                        leap=leap_c,
                        interact=interact_c,
                        climb_vert=climb_c,
                        call_cmd=call_c,
                        dt=dt_sim,
                    )
                    real_speed = math.sqrt(
                        ag_now.vel_xyz[0] ** 2
                        + ag_now.vel_xyz[1] ** 2
                        + ag_now.vel_xyz[2] ** 2
                    )

                    # 2) Lightweight behavioral/gaze update when authored clips own 40-bone poses
                    lp_phase = 1.0 - (ag_now.leap_timer / max(1e-3, ag_now.leap_duration)) if ag_now.leap_timer > 0.0 else 0.0
                    if name in driver._anim_ctrls:
                        beh = controllers[name].step_state_only(
                            fwd_speed=real_speed,
                            strafe_speed=0.0,
                            head_dyaw=h_dyaw,
                            head_pitch=h_pitch,
                            z_fix_m=z_fix,
                            eating=(ag_now.eating_timer > 0.0),
                            drinking=(ag_now.drinking_timer > 0.0),
                            in_bush=ag_now.in_bush,
                            at_pet_door=ag_now.at_pet_door,
                            climbing=ag_now.climbing,
                            leaping=(ag_now.leap_timer > 0.0),
                            grooming_role=ag_now.groom_role,
                            calling_kind=ag_now.call_kind,
                            sleeping=ag_now.sleeping,
                            dt=dt_sim,
                        )
                        driver.step_agent_animation(
                            name,
                            behavior=beh,
                            speed_3d=real_speed,
                            body_dyaw=b_dyaw,
                            head_yaw=controllers[name].state.head_yaw,
                            head_pitch=controllers[name].state.head_pitch,
                            head_cock=controllers[name].state.head_cock,
                            vergence_rad=controllers[name].state.vergence_rad,
                            perched=ag_now.perched,
                            grooming_role=ag_now.groom_role,
                            calling_kind=ag_now.call_kind,
                            dt=dt_sim,
                        )
                    else:
                        deltas = controllers[name].step(
                            fwd_speed=real_speed,
                            strafe_speed=0.0,
                            body_dyaw=b_dyaw,
                            head_dyaw=h_dyaw,
                            head_pitch=h_pitch,
                            z_fix_m=z_fix,
                            arousal_ne=ne,
                            eating=(ag_now.eating_timer > 0.0),
                            drinking=(ag_now.drinking_timer > 0.0),
                            in_bush=ag_now.in_bush,
                            at_pet_door=ag_now.at_pet_door,
                            climbing=ag_now.climbing,
                            climb_pitch_rad=ag_now.climb_pitch_rad,
                            leaping=(ag_now.leap_timer > 0.0),
                            leap_phase=lp_phase,
                            grooming_role=ag_now.groom_role,
                            calling_kind=ag_now.call_kind,
                            sleeping=ag_now.sleeping,
                            perched=ag_now.perched,
                            dt=dt_sim,
                        )
                        driver.apply_pose(
                            name,
                            deltas,
                            pelvis_dz=controllers[name].state.pelvis_dz,
                            eye_local_xyz=controllers[name].state.eye_local_xyz,
                            head_yaw=controllers[name].state.head_yaw,
                            head_pitch=controllers[name].state.head_pitch,
                            vergence_rad=controllers[name].state.vergence_rad,
                        )
                    ag_now.behavior = controllers[name].state.behavior.value
                    last_actions[name] = ag_now.behavior
                    if brains_live:
                        expr_w = neuromod_to_expression(da=da, ne=ne, serotonin=sero, pain=pain, hunger=hunger)
                        apply_expression_weights(stage, f"/World/Troop/{name}", expr_w)
                driver.step_world_props(dt=dt_sim)
                last_env = sensors.step(driver.positions_array(), driver.down_speeds_array(), coat_wet, body_temp, w, dt=dt_sim)
                coat_wet = last_env["coat_wetness"]
                body_temp = last_env["body_temp_c"]

            app.update()
            eyes = read_tiled_eyes()
            vis_rgb = read_rgb(portal_annot)

            if res_q is not None:
                obs = SanctuaryObservation(
                    tick_id=tick,
                    eyes_rgb=eyes,
                    sensors=[
                        {
                            "name": name,
                            "under_roof": int(last_env["under_roof"][i]),
                            "ambient_temp_c": round(float(last_env["ambient_temp_c"][i]), 2),
                            "coat_wetness": round(float(last_env["coat_wetness"][i]), 3),
                            "body_temp_c": round(float(last_env["body_temp_c"][i]), 2),
                            "pain_nociception": round(float(last_env["pain_nociception"][i]), 3),
                            "bumped": bool(driver.agents[name].bumped),
                            "reward": round(float(driver.agents[name].reward_pending), 3),
                            "proprio_vel_3d": [round(float(v), 3) for v in driver.agents[name].vel_xyz],
                            "distance_m": round(float(driver.agents[name].distance_m), 4),
                            "max_joint_deg": round(float(driver.agents[name].max_joint_deg), 2),
                            "fruits_eaten": int(driver.agents[name].fruits_eaten),
                            "drinks": int(driver.agents[name].drinks),
                            "head_yaw": round(float(driver.agents[name].head_yaw), 4),
                            "head_pitch": round(float(driver.agents[name].head_pitch), 4),
                            "tactile_force": round(float(driver.agents[name].tactile_force), 3),
                            "tactile_yield": round(float(driver.agents[name].tactile_yield), 3),
                            "holding_load": round(float(driver.agents[name].holding_load), 3),
                            "grounded": bool(driver.agents[name].grounded),
                            "surface_tilt": [round(float(t), 4) for t in driver.agents[name].surface_tilt],
                            "audio_ego": driver.agents[name].audio_ego,
                        }
                        for i, name in enumerate(TROOP_NAMES)
                    ],
                    weather={
                        "phase": round(w.phase, 4),
                        "sun_elev": round(w.sun_elev, 4),
                        "outdoor_temp_c": round(w.outdoor_temp_c, 2),
                        "indoor_temp_c": indoor_temp_c,
                        "weather": w.weather,
                        "raining": w.weather == "rain",
                        "snowing": w.weather == "snow",
                    },
                )
                res_q.put(obs)

            fps_count += 1
            now = time.perf_counter()
            if now - last_fps_ts >= 1.0:
                fps_ema = round(fps_count / (now - last_fps_ts), 1)
                fps_count = 0
                last_fps_ts = now
                if tick % 30 == 0 or vram_mb <= 0.0:
                    vram_mb = _gpu_vram_used_mb()

            brains_live = (now - last_brain_ts) < 3.0 if last_brain_ts > 0.0 else False
            viewer_active = (tick < 4) or ((time.monotonic() - bridge.last_viewer_ts) < 2.5)
            jpeg_encoder.submit(
                vis_rgb,
                eyes,
                {
                    "engine": f"NVIDIA Isaac Sim {isaac_ver}",
                    "tick": tick,
                    "fps": fps_ema,
                    "vram_used_mb": round(vram_mb, 1),
                    "brains_connected": brains_live,
                    "weather": {
                        "phase": round(w.phase, 3),
                        "sun_elev": round(w.sun_elev, 3),
                        "weather": w.weather,
                        "outdoor_temp_c": round(w.outdoor_temp_c, 1),
                        "indoor_temp_c": indoor_temp_c,
                        "cct_kelvin": round(w.cct_kelvin, 0),
                    },
                    "caregiver": {
                        "x": round(driver.caregiver.x, 2),
                        "y": round(driver.caregiver.y, 2),
                        "z": round(driver.caregiver.z, 2),
                        "yaw_deg": round(math.degrees(driver.caregiver.yaw_rad) % 360.0, 1),
                        "crouching": bool(driver.caregiver.crouching),
                        "inside_cabin": bool(-5.45 <= driver.caregiver.x <= -1.55 and -2.45 <= driver.caregiver.y <= 2.45),
                    },
                    "recent_calls": list(driver.recent_call_events),
                    "active_treats": sum(1 for t in driver._treats if t["active"]),
                    "agents": [
                        {
                            "name": name.title(),
                            "key": name,
                            "action": last_actions.get(name, "ALERT_PERCH"),
                            "behavior": driver.agents[name].behavior,
                            "social_call": driver.agents[name].call_kind,
                            "groom_role": driver.agents[name].groom_role,
                            "under_roof": bool(int(last_env["under_roof"][i])),
                            "ambient_temp_c": round(float(last_env["ambient_temp_c"][i]), 1),
                            "coat_wetness": round(float(last_env["coat_wetness"][i]), 2),
                            "fruits_eaten": int(driver.agents[name].fruits_eaten),
                            "drinks": int(driver.agents[name].drinks),
                            "social_calls": int(driver.agents[name].social_calls),
                            "distance_m": round(float(driver.agents[name].distance_m), 2),
                        }
                        for i, name in enumerate(TROOP_NAMES)
                    ],
                },
                encode_images=viewer_active,
            )
            if not paused:
                tick += 1

            # Gentle pacing when idle (no brain) so GPU fans stay calm
            if pkt is None:
                rem = (1.0 / 16.0) - (time.perf_counter() - t_loop)
                if rem > 0.002:
                    time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        jpeg_encoder.close()
        http_server.close()
        tcp_server.close()
        timeline.stop()
        app.close()
