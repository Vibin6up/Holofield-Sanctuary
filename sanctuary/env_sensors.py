"""GPU NVIDIA Warp (`warp-lang`) environmental sensors, roof occlusion & precipitation.

Computes physically grounded interoceptive signals for Holofield marmosets with
zero hardcoded shelter behavior:
  - Exact upward raycast against `/World/Cabin/RoofOccluder` (`wp.mesh_query_ray`).
  - Spatial thermal field: cozy hearth inverse-square warmth inside cabin vs.
    circadian outdoor temperature, wind-chill & evaporative coat cooling.
  - Wetness accumulation outdoors during rain/snow (or inside the water stream)
    and natural drying indoors accelerated near hearth radiation.
  - Lagarde porous-surface wetness factors `(albedo_mult, roughness_mult)` for
    outdoor PBR materials.
  - Fall-impact nociceptive pain spike.
  - Roof-occluded precipitation particle pool (`N = 2048`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from pxr import Usd, UsdGeom

try:
    import warp as wp
    _HAS_WARP = True
except Exception:  # pragma: no cover - optional fallback for pure CPU envs
    wp = None  # type: ignore[assignment]
    _HAS_WARP = False


def stream_center_x(y: float) -> float:
    return 3.6 + 0.55 * math.sin(0.45 * y)


def lagarde_wetness_factors(wetness: float) -> tuple[float, float]:
    """Return (albedo_mult, roughness_mult) for porous outdoor PBR surfaces."""
    w = max(0.0, min(1.0, float(wetness)))
    return (1.0 - 0.45 * w, 1.0 - 0.55 * w)


@dataclass
class WeatherSnapshot:
    phase: float
    sun_elev: float
    moon_elev: float
    star_alpha: float
    outdoor_temp_c: float
    indoor_base_temp_c: float
    weather: str  # "clear", "rain", "snow"
    precip_intensity: float
    wind_speed: float
    cct_kelvin: float


def circadian_weather_state(
    phase: float,
    *,
    weather_override: str | None = None,
    precip_override: float | None = None,
    outdoor_temp_override: float | None = None,
) -> WeatherSnapshot:
    p = float(phase) % 1.0
    sun_elev = -math.cos(2.0 * math.pi * p)
    moon_elev = -sun_elev
    star_alpha = max(0.0, min(1.0, (-sun_elev - 0.10) / 0.50))
    outdoor_temp = (
        float(outdoor_temp_override)
        if outdoor_temp_override is not None
        else (13.0 + 9.0 * sun_elev)
    )
    if weather_override is not None:
        weather = weather_override
        precip = float(precip_override) if precip_override is not None else (0.8 if weather in ("rain", "snow") else 0.0)
    else:
        weather = "clear"
        precip = 0.0
    wind = 0.18 + 0.55 * precip
    if sun_elev < -0.10:
        cct = 7400.0
    elif sun_elev < 0.25:
        t = (sun_elev + 0.10) / 0.35
        cct = 2400.0 + (5600.0 - 2400.0) * t
    else:
        cct = 5900.0 if weather == "clear" else 6800.0
    return WeatherSnapshot(
        phase=p,
        sun_elev=sun_elev,
        moon_elev=moon_elev,
        star_alpha=star_alpha,
        outdoor_temp_c=outdoor_temp,
        indoor_base_temp_c=22.5,
        weather=weather,
        precip_intensity=precip,
        wind_speed=wind,
        cct_kelvin=cct,
    )


def extract_mesh_world_tris(usdc_path: Path, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load world-space vertices (V, 3) float32 and triangulated indices (T*3,) int32."""
    stage = Usd.Stage.Open(str(usdc_path))
    if stage is None:
        raise FileNotFoundError(f"Could not open USD stage: {usdc_path}")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise KeyError(f"Missing prim {prim_path} in {usdc_path}")
    mesh = UsdGeom.Mesh(prim)
    xcache = UsdGeom.XformCache()
    mat = xcache.GetLocalToWorldTransform(prim)
    pts = np.asarray([[mat.Transform(p)[0], mat.Transform(p)[1], mat.Transform(p)[2]] for p in mesh.GetPointsAttr().Get()], dtype=np.float32)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    tris: list[int] = []
    cur = 0
    for c in counts:
        for i in range(1, c - 1):
            tris.extend([indices[cur], indices[cur + i], indices[cur + i + 1]])
        cur += c
    return pts, np.asarray(tris, dtype=np.int32)


if _HAS_WARP:
    @wp.kernel
    def _roof_raycast_kernel(
        mesh_id: wp.uint64,
        positions: wp.array(dtype=wp.vec3),
        under_roof: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        p = positions[i]
        hit = wp.mesh_query_ray(mesh_id, wp.vec3(p[0], p[1], p[2] + 0.05), wp.vec3(0.0, 0.0, 1.0), 12.0)
        under_roof[i] = 1 if hit.result else 0

    @wp.kernel
    def _env_step_kernel(
        positions: wp.array(dtype=wp.vec3),
        under_roof: wp.array(dtype=wp.int32),
        down_speeds: wp.array(dtype=wp.float32),
        coat_wetness: wp.array(dtype=wp.float32),
        body_temp_c: wp.array(dtype=wp.float32),
        ambient_temp_c: wp.array(dtype=wp.float32),
        pain_out: wp.array(dtype=wp.float32),
        hearth_pos: wp.vec3,
        outdoor_temp_c: float,
        indoor_base_temp_c: float,
        precip_intensity: float,
        wind_speed: float,
        dt: float,
    ):
        i = wp.tid()
        p = positions[i]
        roofed = under_roof[i]

        # Stream proximity
        sx = 3.6 + 0.55 * wp.sin(0.45 * p[1])
        in_stream = 1 if (wp.abs(p[0] - sx) < 0.72 and wp.abs(p[1]) < 7.2 and p[2] < 0.16) else 0

        dx = p[0] - hearth_pos[0]
        dy = p[1] - hearth_pos[1]
        dz = p[2] - hearth_pos[2]
        d2 = dx * dx + dy * dy + dz * dz

        # Spatial ambient temperature T(x) with sun/shade contrast (+3.5 C in open clearing)
        hearth_boost = 12.0 / (1.0 + 0.65 * d2)
        if roofed == 1:
            t_amb = indoor_base_temp_c + hearth_boost
        else:
            sun_warm = 3.5 if (precip_intensity < 0.05 and wind_speed < 0.8) else 0.0
            t_amb = outdoor_temp_c - 3.2 * wind_speed + 0.18 * hearth_boost + sun_warm
        ambient_temp_c[i] = t_amb

        # Coat wetness dynamics
        w = coat_wetness[i]
        if in_stream == 1:
            w = wp.min(1.0, w + 0.65 * dt)
        elif roofed == 0 and precip_intensity > 0.01:
            w = wp.min(1.0, w + 0.22 * precip_intensity * dt)
        else:
            dry_rate = 0.04 + (0.09 if roofed == 1 else 0.0) + 0.012 * hearth_boost
            w = wp.max(0.0, w - dry_rate * dt)
        coat_wetness[i] = w

        # Body core temperature (marmoset homeostatic target ~38.0 C)
        target_core = 38.0 + 0.04 * (t_amb - 24.0) - 1.8 * w * wp.max(0.0, (22.0 - t_amb) / 18.0)
        tb = body_temp_c[i] + (target_core - body_temp_c[i]) * wp.min(1.0, 0.25 * dt)
        body_temp_c[i] = tb

        # Fall-impact + radiant hearth-flame burn nociceptive pain spike (d < 0.72 m!)
        v_down = down_speeds[i]
        fall_pain = wp.clamp((v_down - 3.2) * 0.35, 0.0, 1.0)
        d_h = wp.sqrt(d2)
        burn_pain = wp.clamp((0.72 - d_h) / 0.32, 0.0, 1.0) if (roofed == 1) else 0.0
        pain_out[i] = wp.max(fall_pain, burn_pain)

    @wp.kernel
    def _precip_step_kernel(
        mesh_id: wp.uint64,
        pos: wp.array(dtype=wp.vec3),
        phases: wp.array(dtype=wp.float32),
        respawn_seeds: wp.array(dtype=wp.vec3),
        base_vel: wp.vec3,
        flutter_amp: float,
        sim_time: float,
        dt: float,
    ):
        i = wp.tid()
        p = pos[i]
        ph = phases[i]
        vx = base_vel[0] + flutter_amp * wp.sin(1.7 * sim_time + ph)
        vy = base_vel[1] + flutter_amp * wp.cos(1.3 * sim_time + 1.7 * ph)
        vz = base_vel[2]
        step = wp.vec3(vx * dt, vy * dt, vz * dt)
        dist = wp.length(step)
        dir_v = step / wp.max(dist, 1e-6)
        hit = wp.mesh_query_ray(mesh_id, p, dir_v, dist + 0.08)
        np_ = p + step
        under_now = wp.mesh_query_ray(mesh_id, wp.vec3(np_[0], np_[1], np_[2] + 0.04), wp.vec3(0.0, 0.0, 1.0), 10.0)
        if hit.result or under_now.result or np_[2] <= 0.04 or wp.abs(np_[0]) > 8.2 or wp.abs(np_[1]) > 8.2:
            pos[i] = respawn_seeds[i]
        else:
            pos[i] = np_


class SanctuaryEnvSensors:
    """GPU Warp (or CPU NumPy fallback) roof-occlusion, thermal, wetness & precip engine."""

    def __init__(
        self,
        usdc_path: Path,
        *,
        roof_prim_path: str = "/World/Cabin/RoofOccluder",
        hearth_pos: Tuple[float, float, float] = (-4.85, 0.0, 0.38),
        n_precip: int = 3072,
        device: str | None = None,
    ) -> None:
        self.hearth_pos = tuple(float(c) for c in hearth_pos)
        self.verts, self.indices = extract_mesh_world_tris(usdc_path, roof_prim_path)
        self.n_precip = int(n_precip)
        self.use_warp = False
        self.device = "cpu"

        if _HAS_WARP:
            try:
                wp.init()
                # Default to CPU BVH so N=4 agents cause zero CUDA allocs / GPU sync stalls inside RTX!
                chosen = device or "cpu"
                self.device = chosen
                self._wp_mesh = wp.Mesh(
                    points=wp.array(self.verts, dtype=wp.vec3, device=chosen),
                    indices=wp.array(self.indices, dtype=wp.int32, device=chosen),
                )
                self.use_warp = True
            except Exception:
                self.use_warp = False

        rng = np.random.default_rng(2026)
        self._precip_seeds = np.stack(
            [
                rng.uniform(-7.6, 7.6, self.n_precip),
                rng.uniform(-7.6, 7.6, self.n_precip),
                rng.uniform(4.8, 6.8, self.n_precip),
            ],
            axis=-1,
        ).astype(np.float32)
        self._precip_phases = rng.uniform(0.0, 2.0 * math.pi, self.n_precip).astype(np.float32)
        self.precip_pos = self._precip_seeds.copy()
        self.precip_pos[:, 2] = rng.uniform(0.25, 6.5, self.n_precip).astype(np.float32)
        self._sim_time = 0.0
        self._wp_pos = None
        self._wp_seeds = None
        self._wp_phases = None
        if self.use_warp:
            self._wp_pos = wp.array(self.precip_pos, dtype=wp.vec3, device=self.device)
            self._wp_seeds = wp.array(self._precip_seeds, dtype=wp.vec3, device=self.device)
            self._wp_phases = wp.array(self._precip_phases, dtype=wp.float32, device=self.device)

        # Precompute XY roof footprint fallback for non-Warp environments
        self._roof_xmin = float(self.verts[:, 0].min())
        self._roof_xmax = float(self.verts[:, 0].max())
        self._roof_ymin = float(self.verts[:, 1].min())
        self._roof_ymax = float(self.verts[:, 1].max())
        self._roof_zmin = float(self.verts[:, 2].min())

    def query_under_roof(self, positions: np.ndarray) -> np.ndarray:
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        n = pos.shape[0]
        if self.use_warp:
            wp_pos = wp.array(pos, dtype=wp.vec3, device=self.device)
            wp_out = wp.zeros(n, dtype=wp.int32, device=self.device)
            wp.launch(_roof_raycast_kernel, dim=n, inputs=[self._wp_mesh.id, wp_pos, wp_out], device=self.device)
            return wp_out.numpy()
        return (
            (pos[:, 0] >= self._roof_xmin)
            & (pos[:, 0] <= self._roof_xmax)
            & (pos[:, 1] >= self._roof_ymin)
            & (pos[:, 1] <= self._roof_ymax)
            & (pos[:, 2] < self._roof_zmin + 0.5)
        ).astype(np.int32)

    def step(
        self,
        positions: np.ndarray,
        down_speeds: np.ndarray,
        coat_wetness: np.ndarray,
        body_temp_c: np.ndarray,
        weather: WeatherSnapshot,
        dt: float = 0.05,
    ) -> dict[str, np.ndarray]:
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        vdown = np.ascontiguousarray(down_speeds, dtype=np.float32)
        wet = np.ascontiguousarray(coat_wetness, dtype=np.float32).copy()
        tb = np.ascontiguousarray(body_temp_c, dtype=np.float32).copy()
        n = pos.shape[0]
        under_roof = self.query_under_roof(pos)

        if self.use_warp:
            wp_pos = wp.array(pos, dtype=wp.vec3, device=self.device)
            wp_roof = wp.array(under_roof, dtype=wp.int32, device=self.device)
            wp_vdown = wp.array(vdown, dtype=wp.float32, device=self.device)
            wp_wet = wp.array(wet, dtype=wp.float32, device=self.device)
            wp_tb = wp.array(tb, dtype=wp.float32, device=self.device)
            wp_tamb = wp.zeros(n, dtype=wp.float32, device=self.device)
            wp_pain = wp.zeros(n, dtype=wp.float32, device=self.device)
            wp.launch(
                _env_step_kernel,
                dim=n,
                inputs=[
                    wp_pos,
                    wp_roof,
                    wp_vdown,
                    wp_wet,
                    wp_tb,
                    wp_tamb,
                    wp_pain,
                    wp.vec3(*self.hearth_pos),
                    float(weather.outdoor_temp_c),
                    float(weather.indoor_base_temp_c),
                    float(weather.precip_intensity),
                    float(weather.wind_speed),
                    float(dt),
                ],
                device=self.device,
            )
            wet = wp_wet.numpy()
            tb = wp_tb.numpy()
            tamb = wp_tamb.numpy()
            pain = wp_pain.numpy()
        else:
            tamb = np.zeros(n, dtype=np.float32)
            pain = np.zeros(n, dtype=np.float32)
            hx, hy, hz = self.hearth_pos
            for i in range(n):
                x, y, z = pos[i]
                sx = stream_center_x(float(y))
                in_stream = abs(x - sx) < 0.72 and abs(y) < 7.2 and z < 0.16
                d2 = (x - hx) ** 2 + (y - hy) ** 2 + (z - hz) ** 2
                hb = 12.0 / (1.0 + 0.65 * d2)
                sun_warm = 3.5 if (weather.precip_intensity < 0.05 and weather.wind_speed < 0.8) else 0.0
                tamb[i] = (
                    weather.indoor_base_temp_c + hb
                    if under_roof[i]
                    else weather.outdoor_temp_c - 3.2 * weather.wind_speed + 0.18 * hb + sun_warm
                )
                if in_stream:
                    wet[i] = min(1.0, wet[i] + 0.65 * dt)
                elif not under_roof[i] and weather.precip_intensity > 0.01:
                    wet[i] = min(1.0, wet[i] + 0.22 * weather.precip_intensity * dt)
                else:
                    dry_rate = 0.04 + (0.09 if under_roof[i] else 0.0) + 0.012 * hb
                    wet[i] = max(0.0, wet[i] - dry_rate * dt)
                target = 38.0 + 0.04 * (tamb[i] - 24.0) - 1.8 * wet[i] * max(0.0, (22.0 - tamb[i]) / 18.0)
                tb[i] += (target - tb[i]) * min(1.0, 0.25 * dt)
                fall_pain = float(np.clip((vdown[i] - 3.2) * 0.35, 0.0, 1.0))
                burn_pain = float(np.clip((0.72 - math.sqrt(d2)) / 0.32, 0.0, 1.0)) if under_roof[i] else 0.0
                pain[i] = max(fall_pain, burn_pain)

        return {
            "under_roof": under_roof,
            "ambient_temp_c": tamb,
            "coat_wetness": wet,
            "body_temp_c": tb,
            "pain_nociception": pain,
        }

    def step_precipitation(self, weather: WeatherSnapshot, dt: float = 0.04) -> np.ndarray:
        """Advance roof-occluded rain/snow droplets using persistent Warp GPU arrays."""
        if weather.weather not in ("rain", "snow") or weather.precip_intensity <= 0.01:
            return self.precip_pos
        self._sim_time += float(dt)
        bx = 0.65 * weather.wind_speed
        by = 1.65 * weather.wind_speed
        bz = -9.5 if weather.weather == "rain" else -1.65
        flutter = 0.0 if weather.weather == "rain" else 0.42
        if self.use_warp and self._wp_pos is not None:
            wp.launch(
                _precip_step_kernel,
                dim=self.n_precip,
                inputs=[
                    self._wp_mesh.id,
                    self._wp_pos,
                    self._wp_phases,
                    self._wp_seeds,
                    wp.vec3(float(bx), float(by), float(bz)),
                    float(flutter),
                    float(self._sim_time),
                    float(dt),
                ],
                device=self.device,
            )
            self.precip_pos = self._wp_pos.numpy()
        else:
            vx = bx + flutter * np.sin(1.7 * self._sim_time + self._precip_phases)
            vy = by + flutter * np.cos(1.3 * self._sim_time + 1.7 * self._precip_phases)
            nxt = self.precip_pos + np.stack([vx, vy, np.full(self.n_precip, bz, dtype=np.float32)], axis=-1) * dt
            under = self.query_under_roof(nxt)
            reset = (under == 1) | (nxt[:, 2] <= 0.04) | (np.abs(nxt[:, 0]) > 8.2) | (np.abs(nxt[:, 1]) > 8.2)
            nxt[reset] = self._precip_seeds[reset]
            self.precip_pos = nxt
        return self.precip_pos
