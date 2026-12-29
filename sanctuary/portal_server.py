"""Pure-stdlib HTTP live browser portal for Holofield-Sanctuary (Stage S5 / v0.5.0).

Zero `pxr` / `isaacsim` imports so unit tests run directly inside `.venv-sanctuary`.
Features:
  - Thread-safe `PortalBridge` exchanging JPEG frames, stereo retina strips,
    telemetry, and live camera/weather/time/door/pause controls.
  - Responsive dark-glass UI with **`setPointerCapture` drag-to-orbit**
    (`touch-action: none`, `user-select: none`, `draggable="false"`), scroll zoom,
    WASD/QE camera pan, camera preset pills, weather & time controls, human door
    toggle, live 4x2 stereo retina strip, and 4-marmoset telemetry cards.
"""
from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Tiny 1x1 dark JPEG placeholder served before the first Isaac Sim frame arrives
_FALLBACK_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010101004800480000ffdb004300030202020202030202020303030304060404040404080606050609080a0a090809090a0c0f0c0a0b0e0b09090d110d0e0f101011100a0c12131210130f101010ffc9000b080001000101011100ffcc000600101005ffda0008010100003f00d2cf20ffd9"
)

_ALLOWED_CAMERAS = {"avatar", "avatar_3p", "visitor", "cabin", "stream", "momo", "pip", "kiki", "luna", "orbit"}
_ALLOWED_WEATHER = {"auto", "clear", "rain", "snow"}
_ALLOWED_TOD = {"auto", "day", "sunset", "night", "manual"}


class PortalBridge:
    """Thread-safe shared state between the HTTP server and Isaac Sim 6.3 render loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame_jpg: bytes = _FALLBACK_JPEG
        self._eyes_jpg: bytes = _FALLBACK_JPEG
        self._telemetry: dict[str, Any] = {
            "engine": "NVIDIA Isaac Sim 6.3",
            "tick": 0,
            "fps": 0.0,
            "vram_used_mb": 0.0,
            "brains_connected": False,
            "weather": {
                "phase": 0.45,
                "weather": "clear",
                "outdoor_temp_c": 21.0,
                "indoor_temp_c": 26.2,
                "cct_kelvin": 5600,
            },
            "agents": [],
        }
        self._controls: dict[str, Any] = {
            "camera_mode": "visitor",
            "orbit_yaw": -0.65,
            "orbit_pitch": 0.34,
            "orbit_dist": 5.4,
            "orbit_dirty": False,
            "target_xyz": [-0.95, 0.35, 0.80],
            "weather_mode": "auto",
            "time_of_day": "auto",
            "time_phase": 0.48,
            "human_door_open": False,
            "paused": False,
            "avatar_crouch": False,
            "marmoset_pov": "3p",
            "day_length_sec": 900.0,
        }
        self._move_delta = [0.0, 0.0, 0.0]
        self._avatar_input = {"fwd": 0.0, "strafe": 0.0, "dyaw": 0.0, "dpitch": 0.0, "wave": False, "toss_fruit": False, "interact": False, "call_cue": False}
        self.last_viewer_ts: float = 0.0
        self.instinct_assist: float = 1.0

    def update_media(
        self,
        *,
        frame_jpg: bytes | None = None,
        eyes_jpg: bytes | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if frame_jpg:
                self._frame_jpg = frame_jpg
            if eyes_jpg:
                self._eyes_jpg = eyes_jpg
            if telemetry is not None:
                self._telemetry = dict(telemetry)

    def get_frame_jpg(self) -> bytes:
        self.last_viewer_ts = time.monotonic()
        with self._lock:
            return self._frame_jpg

    def get_eyes_jpg(self) -> bytes:
        self.last_viewer_ts = time.monotonic()
        with self._lock:
            return self._eyes_jpg

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._telemetry,
                "controls": {
                    **self._controls,
                    "target_xyz": list(self._controls["target_xyz"]),
                },
            }

    def get_controls(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._controls,
                "target_xyz": list(self._controls["target_xyz"]),
            }

    def set_target(self, xyz: tuple[float, float, float]) -> None:
        with self._lock:
            self._controls["target_xyz"] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]

    def consume_move_delta(self) -> tuple[float, float, float]:
        with self._lock:
            out = (self._move_delta[0], self._move_delta[1], self._move_delta[2])
            self._move_delta = [0.0, 0.0, 0.0]
            return out

    def consume_avatar_input(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._avatar_input)
            out["crouch"] = bool(self._controls.get("avatar_crouch", False))
            self._avatar_input = {"fwd": 0.0, "strafe": 0.0, "dyaw": 0.0, "dpitch": 0.0, "wave": False, "toss_fruit": False, "interact": False, "call_cue": False}
            return out

    def apply_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cam = payload.get("camera_mode")
            if isinstance(cam, str) and cam in _ALLOWED_CAMERAS:
                self._controls["camera_mode"] = cam
                if cam == "visitor":
                    self._controls["orbit_yaw"] = -0.65
                    self._controls["orbit_pitch"] = 0.34
                    self._controls["orbit_dist"] = 5.4
                    self._controls["target_xyz"] = [-0.95, 0.35, 0.80]
                    self._controls["orbit_dirty"] = False
                elif cam == "orbit":
                    self._controls["orbit_dirty"] = True

            is_avatar = self._controls["camera_mode"] in ("avatar", "avatar_3p")

            if "orbit_dyaw" in payload:
                dy = float(payload["orbit_dyaw"])
                if is_avatar:
                    self._avatar_input["dyaw"] += dy
                else:
                    self._controls["orbit_yaw"] = float(self._controls["orbit_yaw"]) + dy
                    self._controls["orbit_dirty"] = True
                    if self._controls["camera_mode"] == "visitor":
                        self._controls["camera_mode"] = "orbit"
            if "orbit_dpitch" in payload:
                dp = float(payload["orbit_dpitch"])
                if is_avatar:
                    self._avatar_input["dpitch"] -= dp
                else:
                    p = float(self._controls["orbit_pitch"]) + dp
                    self._controls["orbit_pitch"] = max(0.08, min(1.38, p))
                    self._controls["orbit_dirty"] = True
                    if self._controls["camera_mode"] == "visitor":
                        self._controls["camera_mode"] = "orbit"
            if "orbit_ddist" in payload:
                d = float(self._controls["orbit_dist"]) + float(payload["orbit_ddist"])
                self._controls["orbit_dist"] = max(0.85, min(18.0, d))
                self._controls["orbit_dirty"] = True
                if self._controls["camera_mode"] == "visitor":
                    self._controls["camera_mode"] = "orbit"

            if "move" in payload and isinstance(payload["move"], (list, tuple)) and len(payload["move"]) == 3:
                mx = max(-1.5, min(1.5, float(payload["move"][0])))
                my = max(-1.5, min(1.5, float(payload["move"][1])))
                mz = max(-1.5, min(1.5, float(payload["move"][2])))
                if is_avatar:
                    self._avatar_input["strafe"] += mx
                    self._avatar_input["fwd"] += my
                else:
                    self._move_delta[0] += mx
                    self._move_delta[1] += my
                    self._move_delta[2] += mz
                    self._controls["orbit_dirty"] = True
                    if self._controls["camera_mode"] == "visitor":
                        self._controls["camera_mode"] = "orbit"

            if "avatar_crouch" in payload:
                self._controls["avatar_crouch"] = bool(payload["avatar_crouch"])
            if payload.get("avatar_wave"):
                self._avatar_input["wave"] = True
            if payload.get("avatar_toss_fruit"):
                self._avatar_input["toss_fruit"] = True
            if payload.get("avatar_interact"):
                self._avatar_input["interact"] = True
            if payload.get("avatar_call_cue"):
                self._avatar_input["call_cue"] = True
            if "instinct_assist" in payload:
                self.instinct_assist = max(0.0, min(1.0, float(payload["instinct_assist"])))
            if "avatar_dyaw" in payload:
                self._avatar_input["dyaw"] += max(-0.8, min(0.8, float(payload["avatar_dyaw"])))

            wm = payload.get("weather_mode")
            if isinstance(wm, str) and wm in _ALLOWED_WEATHER:
                self._controls["weather_mode"] = wm

            tod = payload.get("time_of_day")
            if isinstance(tod, str) and tod in _ALLOWED_TOD:
                self._controls["time_of_day"] = tod

            if "time_phase" in payload:
                self._controls["time_phase"] = max(0.0, min(1.0, float(payload["time_phase"])))
                self._controls["time_of_day"] = "manual"

            if "human_door_open" in payload:
                self._controls["human_door_open"] = bool(payload["human_door_open"])

            if "paused" in payload:
                self._controls["paused"] = bool(payload["paused"])

            if "day_length_sec" in payload:
                self._controls["day_length_sec"] = max(30.0, min(7200.0, float(payload["day_length_sec"])))

            if "marmoset_pov" in payload and payload["marmoset_pov"] in ("1p", "3p"):
                self._controls["marmoset_pov"] = str(payload["marmoset_pov"])

            return {
                **self._controls,
                "target_xyz": list(self._controls["target_xyz"]),
            }


_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Holofield Sanctuary — Live Isaac Sim 6.3 Portal</title>
<style>
  :root {
    --bg: #0c1015;
    --panel: rgba(20, 26, 34, 0.86);
    --border: rgba(148, 163, 184, 0.18);
    --text: #e8eef5;
    --muted: #93a3b8;
    --accent: #38bdf8;
    --accent-2: #34d399;
    --warn: #fbbf24;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: radial-gradient(circle at top right, #162231 0%, var(--bg) 52%);
    color: var(--text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
    min-height: 100vh;
  }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 14px 16px 28px; display: flex; flex-direction: column; gap: 12px; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 14px; backdrop-filter: blur(12px);
  }
  .brand { font-weight: 700; letter-spacing: -0.01em; font-size: 16px; display: flex; align-items: center; gap: 8px; }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; font-size: 12px; }
  .badge {
    padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border);
    background: rgba(15, 23, 42, 0.65); color: var(--muted); white-space: nowrap;
  }
  .badge.live { color: #10b981; border-color: rgba(16, 185, 129, 0.45); background: rgba(16, 185, 129, 0.12); }
  .badge.warn { color: var(--warn); border-color: rgba(251, 191, 36, 0.4); }
  .badge.temp-cold { color: #7dd3fc; border-color: rgba(56, 189, 248, 0.48); background: rgba(14, 165, 233, 0.16); }
  .badge.temp-cool { color: #5eead4; border-color: rgba(45, 212, 191, 0.42); background: rgba(20, 184, 166, 0.12); }
  .badge.temp-mild { color: #86efac; border-color: rgba(74, 222, 128, 0.42); background: rgba(34, 197, 94, 0.12); }
  .badge.temp-warm { color: #fcd34d; border-color: rgba(251, 191, 36, 0.48); background: rgba(245, 158, 11, 0.16); }
  .grid { display: grid; grid-template-columns: 1fr 310px; gap: 12px; align-items: start; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 12px; backdrop-filter: blur(12px);
  }
  .viewport-box {
    position: relative; width: 100%; aspect-ratio: 16 / 9; border-radius: 10px; overflow: hidden;
    background: #070a0e; border: 1px solid rgba(255,255,255,0.08);
    cursor: grab; touch-action: none; user-select: none; -webkit-user-select: none;
  }
  .viewport-box.dragging { cursor: grabbing; }
  .viewport-box img {
    width: 100%; height: 100%; object-fit: cover; display: block;
    pointer-events: none; user-select: none; -webkit-user-drag: none;
  }
  .vp-hint {
    position: absolute; right: 10px; bottom: 8px; font-size: 11px; color: rgba(232,238,245,0.75);
    background: rgba(7,10,14,0.58); padding: 3px 8px; border-radius: 6px; pointer-events: none;
  }
  .btn-fs-overlay {
    position: absolute; top: 10px; right: 10px; z-index: 20;
    background: rgba(12, 16, 21, 0.72); border: 1px solid rgba(255,255,255,0.22);
    backdrop-filter: blur(8px); font-weight: 600; padding: 6px 10px;
  }
  .cam-toast {
    position: absolute; top: 16px; left: 50%; transform: translateX(-50%); z-index: 40;
    padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600;
    color: #e0f2fe; background: rgba(10, 14, 20, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.45); backdrop-filter: blur(10px);
    pointer-events: none; opacity: 0; transition: opacity 0.18s ease;
    white-space: nowrap;
  }
  .cam-toast.show { opacity: 1; }
  .viewport-box:fullscreen, .viewport-box:-webkit-full-screen, .viewport-box.vp-fullscreen {
    position: fixed; inset: 0; z-index: 9999; width: 100vw; height: 100vh;
    aspect-ratio: auto; border-radius: 0; border: none; background: #000;
  }
  .viewport-box:fullscreen .btn-fs-overlay,
  .viewport-box:-webkit-full-screen .btn-fs-overlay,
  .viewport-box.vp-fullscreen .btn-fs-overlay { display: none; }
  .viewport-box:fullscreen .vp-hint,
  .viewport-box:-webkit-full-screen .vp-hint,
  .viewport-box.vp-fullscreen .vp-hint { display: none; }
  .fs-hud {
    display: none; position: absolute; inset: 0; z-index: 30; pointer-events: none;
    flex-direction: column; justify-content: space-between; padding: 12px;
  }
  .viewport-box:fullscreen .fs-hud,
  .viewport-box:-webkit-full-screen .fs-hud,
  .viewport-box.vp-fullscreen .fs-hud { display: flex; }
  .fs-hud.hud-hidden .fs-bar { opacity: 0; pointer-events: none; }
  .fs-hud.hud-hidden .fs-restore { display: inline-flex; pointer-events: auto; }
  .fs-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px;
    pointer-events: auto; background: rgba(10, 14, 20, 0.68); border: 1px solid rgba(255,255,255,0.16);
    border-radius: 12px; padding: 8px 10px; backdrop-filter: blur(10px);
    transition: opacity 0.16s ease;
  }
  .fs-group { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; }
  .fs-bar button { padding: 5px 8px; font-size: 11px; background: rgba(30, 41, 59, 0.78); }
  .fs-restore {
    display: none; position: absolute; top: 12px; right: 12px;
    background: rgba(10, 14, 20, 0.72); border: 1px solid rgba(255,255,255,0.22);
    font-size: 11px; padding: 5px 10px; border-radius: 8px;
  }
  .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 10px; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-right: 4px; }
  button {
    background: rgba(30, 41, 59, 0.85); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 500; cursor: pointer;
    transition: background 0.12s ease, border-color 0.12s ease;
  }
  button:hover { background: rgba(51, 65, 85, 0.95); }
  button.active { background: rgba(56, 189, 248, 0.22); border-color: var(--accent); color: #e0f2fe; }
  button.door-open { background: rgba(52, 211, 153, 0.2); border-color: var(--accent-2); color: #d1fae5; }
  input[type="range"] { accent-color: var(--accent); width: 150px; }
  .eyes-wrap { margin-top: 10px; }
  .eyes-strip {
    width: 100%; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08);
    image-rendering: pixelated; display: block; background: #070a0e;
  }
  .eyes-labels {
    display: grid; grid-template-columns: repeat(4, 1fr); text-align: center;
    font-size: 11px; color: var(--muted); margin-top: 4px;
  }
  .agent-list { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
  .agent-card {
    border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px;
    background: rgba(12, 18, 26, 0.72); font-size: 12px;
  }
  .agent-head { display: flex; justify-content: space-between; align-items: center; font-weight: 600; margin-bottom: 4px; }
  .agent-meta { display: grid; grid-template-columns: 1fr 1fr; gap: 2px 8px; color: var(--muted); font-size: 11px; }
  .agent-meta b { color: var(--text); font-weight: 500; }
  .tag { font-size: 10px; padding: 2px 6px; border-radius: 999px; background: rgba(56, 189, 248, 0.16); color: #7dd3fc; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">Holofield Sanctuary <span class="badge">v0.7.0</span></div>
    <div class="pills">
      <span id="b-engine" class="badge">Isaac Sim 6.3</span>
      <span id="b-fps" class="badge">0.0 FPS</span>
      <span id="b-vram" class="badge">VRAM -- MiB</span>
      <span id="b-weather" class="badge">CLEAR</span>
      <span id="b-temp-out" class="badge temp-mild">Out: 21.0°C (70°F)</span>
      <span id="b-temp-in" class="badge temp-warm">Cabin: 26.2°C (79°F)</span>
      <span id="b-brains" class="badge warn">Brains: Standby</span>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div id="vp" class="viewport-box" draggable="false">
        <img id="vp-img" src="/frame.jpg" alt="Live Sanctuary Viewport" draggable="false" />
        <div id="cam-toast" class="cam-toast"></div>
        <button id="btn-fs" class="btn-fs-overlay" type="button" title="Toggle Fullscreen">⛶ Fullscreen</button>
        <div id="vp-hint" class="vp-hint">Drag to orbit · Scroll to zoom · WASD/QE to pan</div>

        <div id="fs-hud" class="fs-hud">
          <button id="btn-fs-restore" class="fs-restore" type="button">Show HUD (H)</button>
          <div class="fs-bar">
            <div class="fs-group">
              <span id="fs-status" class="badge live">LIVE</span>
              <span id="fs-temp-out" class="badge temp-mild">Out 21°C / 70°F</span>
              <span id="fs-temp-in" class="badge temp-warm">Cabin 26°C / 79°F</span>
              <span id="fs-avatar" class="badge">Standing</span>
            </div>
            <div class="fs-group" id="fs-cam-group">
              <button data-cam="avatar">Avatar 1P</button>
              <button data-cam="avatar_3p">Follow</button>
              <button data-cam="visitor">Visitor</button>
              <button data-cam="cabin">Cabin</button>
              <button data-cam="stream">Stream</button>
              <button data-cam="momo">Momo</button>
              <button data-cam="pip">Pip</button>
              <button data-cam="kiki">Kiki</button>
              <button data-cam="luna">Luna</button>
              <button id="fs-mpov" type="button" title="Toggle Marmoset 1st / 3rd Person (V)">POV: 3P</button>
            </div>
          </div>
          <div class="fs-bar">
            <div class="fs-group" id="fs-move-group">
              <button data-hold="fwd">W</button>
              <button data-hold="left">A</button>
              <button data-hold="back">S</button>
              <button data-hold="right">D</button>
              <button data-hold="turnL">↺</button>
              <button data-hold="turnR">↻</button>
              <button id="fs-kneel">Kneel (X)</button>
              <button id="fs-wave">Wave (F)</button>
              <button id="fs-toss">🍎 Fruit (G)</button>
              <button id="fs-door">Door</button>
            </div>
            <div class="fs-group">
              <button data-tod="day">Day</button>
              <button data-tod="sunset">Sunset</button>
              <button data-tod="night">Night</button>
              <button data-wx="clear">Clear</button>
              <button data-wx="rain">Rain</button>
              <button data-wx="snow">Snow</button>
              <button id="fs-sound" type="button" title="Toggle WebAudio Soundscape (M)">🔇</button>
              <button id="btn-fs-hide">Hide HUD (H)</button>
              <button id="btn-fs-exit">✕ Exit</button>
            </div>
          </div>
        </div>
      </div>

      <div class="row" id="cam-row">
        <span class="label">Camera</span>
        <button data-cam="avatar">Enter Avatar (1st Person)</button>
        <button data-cam="avatar_3p">Follow Avatar</button>
        <button data-cam="visitor" class="active">Visitor</button>
        <button data-cam="cabin">Cabin Hearth</button>
        <button data-cam="stream">Stream</button>
        <button data-cam="momo">Momo</button>
        <button data-cam="pip">Pip</button>
        <button data-cam="kiki">Kiki</button>
        <button data-cam="luna">Luna</button>
        <button id="btn-mpov" type="button" title="Toggle Marmoset 1st / 3rd Person (V)">Marmoset POV: 3rd Person</button>
        <button data-cam="orbit">Free Cam</button>
      </div>

      <div class="row" id="avatar-row">
        <span class="label">Avatar</span>
        <button data-hold="fwd">W ↑</button>
        <button data-hold="back">S ↓</button>
        <button data-hold="left">A ←</button>
        <button data-hold="right">D →</button>
        <button data-hold="turnL">↺ Turn L</button>
        <button data-hold="turnR">↻ Turn R</button>
        <button id="btn-kneel">Kneel (X)</button>
        <button id="btn-wave">Wave / Call (F)</button>
        <button id="btn-toss" type="button" title="Toss a fruit treat toward the troop (G)">🍎 Toss Fruit (G)</button>
        <span id="b-avatar" class="badge">Standing</span>
      </div>

      <div class="row" id="env-row">
        <span class="label">Time</span>
        <button data-tod="auto" class="active">Auto</button>
        <button data-tod="day">Day</button>
        <button data-tod="sunset">Sunset</button>
        <button data-tod="night">Night</button>
        <input id="tod-slider" type="range" min="0" max="1" step="0.01" value="0.48" title="Time of Day Phase" />
        <button id="btn-cycle" type="button" title="Day/Night Cycle Length">Cycle: 15m</button>
      </div>

      <div class="row" id="wx-row">
        <span class="label">Weather</span>
        <button data-wx="auto" class="active">Auto</button>
        <button data-wx="clear">Clear</button>
        <button data-wx="rain">Rain</button>
        <button data-wx="snow">Snow</button>
        <button id="btn-door">Human Door: Closed</button>
        <button id="btn-sound" type="button" title="Toggle WebAudio Soundscape (M)">🔇 Sound: Off</button>
        <button id="btn-pause">Pause</button>
        <button id="btn-fs-bar" type="button">⛶ Fullscreen</button>
      </div>

      <div class="eyes-wrap">
        <div class="label" style="margin-bottom:4px;">Live 4×2 Stereo Retina Strip (Lossless 64×64 Foveated Feed)</div>
        <img id="eyes-img" class="eyes-strip" src="/eyes.jpg" alt="Stereo Retina Strip" draggable="false" />
        <div class="eyes-labels">
          <span>Momo (L | R)</span><span>Pip (L | R)</span><span>Kiki (L | R)</span><span>Luna (L | R)</span>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="label">Troop Telemetry (4 Embodied Brains)</div>
      <div id="agent-list" class="agent-list"></div>
    </div>
  </div>
</div>

<script>
(() => {
  const vp = document.getElementById('vp');
  const vpImg = document.getElementById('vp-img');
  const eyesImg = document.getElementById('eyes-img');
  const todSlider = document.getElementById('tod-slider');
  const btnDoor = document.getElementById('btn-door');
  const btnPause = document.getElementById('btn-pause');
  const btnCycle = document.getElementById('btn-cycle');
  const btnKneel = document.getElementById('btn-kneel');
  const btnWave = document.getElementById('btn-wave');
  const btnToss = document.getElementById('btn-toss');
  const btnSound = document.getElementById('btn-sound');
  const vpHint = document.getElementById('vp-hint');
  const fsHud = document.getElementById('fs-hud');
  const btnFs = document.getElementById('btn-fs');
  const btnFsBar = document.getElementById('btn-fs-bar');
  const btnFsExit = document.getElementById('btn-fs-exit');
  const btnFsHide = document.getElementById('btn-fs-hide');
  const btnFsRestore = document.getElementById('btn-fs-restore');
  const fsKneel = document.getElementById('fs-kneel');
  const fsWave = document.getElementById('fs-wave');
  const fsToss = document.getElementById('fs-toss');
  const fsSound = document.getElementById('fs-sound');
  const fsDoor = document.getElementById('fs-door');
  const btnMpov = document.getElementById('btn-mpov');
  const fsMpov = document.getElementById('fs-mpov');

  const marmosetCams = new Set(['momo', 'pip', 'kiki', 'luna']);
  const charRing = ['momo', 'pip', 'kiki', 'luna', 'avatar'];
  const camToast = document.getElementById('cam-toast');
  let toastTimer = null;
  let stateDoorOpen = false;
  let statePaused = false;
  let stateCrouch = false;
  let stateCam = 'visitor';
  let stateMpov = '3p';

  // Pure-WebAudio procedural Sanctuary soundscape (zero external audio files!)
  const SanctuaryAudio = {
    ctx: null,
    enabled: false,
    lastSeq: 0,
    master: null,
    gains: {},
    timer: null,
    init() {
      if (this.ctx) return;
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      this.ctx = ctx;
      const master = ctx.createGain();
      master.gain.value = 0.0;
      master.connect(ctx.destination);
      this.master = master;

      const makeNoise = (sec, pink) => {
        const len = Math.floor(ctx.sampleRate * sec);
        const buf = ctx.createBuffer(1, len, ctx.sampleRate);
        const ch = buf.getChannelData(0);
        let b0 = 0, b1 = 0, b2 = 0;
        for (let i = 0; i < len; i++) {
          const w = Math.random() * 2 - 1;
          if (pink) {
            b0 = 0.997 * b0 + w * 0.029;
            b1 = 0.985 * b1 + w * 0.032;
            b2 = 0.950 * b2 + w * 0.048;
            ch[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2 + w * 0.05) * 1.6));
          } else {
            ch[i] = w;
          }
        }
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.loop = true;
        return src;
      };

      const brookSrc = makeNoise(3.0, true);
      const brookFilt = ctx.createBiquadFilter();
      brookFilt.type = 'bandpass';
      brookFilt.frequency.value = 680;
      brookFilt.Q.value = 1.4;
      const brookGain = ctx.createGain();
      brookGain.gain.value = 0.08;
      brookSrc.connect(brookFilt).connect(brookGain).connect(master);
      brookSrc.start();

      const rainSrc = makeNoise(2.5, false);
      const rainFilt = ctx.createBiquadFilter();
      rainFilt.type = 'highpass';
      rainFilt.frequency.value = 950;
      const rainGain = ctx.createGain();
      rainGain.gain.value = 0.0;
      rainSrc.connect(rainFilt).connect(rainGain).connect(master);
      rainSrc.start();

      const windSrc = makeNoise(3.5, true);
      const windFilt = ctx.createBiquadFilter();
      windFilt.type = 'lowpass';
      windFilt.frequency.value = 340;
      const windGain = ctx.createGain();
      windGain.gain.value = 0.02;
      windSrc.connect(windFilt).connect(windGain).connect(master);
      windSrc.start();

      const fireSrc = makeNoise(2.5, true);
      const fireFilt = ctx.createBiquadFilter();
      fireFilt.type = 'lowpass';
      fireFilt.frequency.value = 220;
      const fireGain = ctx.createGain();
      fireGain.gain.value = 0.03;
      fireSrc.connect(fireFilt).connect(fireGain).connect(master);
      fireSrc.start();

      this.gains = { brook: brookGain, rain: rainGain, wind: windGain, fire: fireGain };
      this.timer = setInterval(() => this._ambientPop(), 550);
    },
    toggle() {
      this.init();
      if (!this.ctx) return;
      if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
      this.enabled = !this.enabled;
      this.master.gain.setTargetAtTime(this.enabled ? 0.55 : 0.0, this.ctx.currentTime, 0.12);
      btnSound.textContent = this.enabled ? '🔊 Sound: On' : '🔇 Sound: Off';
      btnSound.className = this.enabled ? 'active' : '';
      fsSound.textContent = this.enabled ? '🔊' : '🔇';
      fsSound.className = this.enabled ? 'active' : '';
      showCamToast(this.enabled ? 'Soundscape On' : 'Soundscape Muted');
    },
    update(s) {
      if (!this.ctx || !this.enabled) return;
      const wx = s.weather || {};
      const t = this.ctx.currentTime;
      const cam = (s.controls && s.controls.camera_mode) || 'visitor';
      const inside = cam === 'cabin' || ((cam === 'avatar' || cam === 'avatar_3p') && s.caregiver && s.caregiver.inside_cabin);
      const streamBoost = cam === 'stream' ? 0.24 : (inside ? 0.03 : 0.09);
      this.gains.brook.gain.setTargetAtTime(streamBoost, t, 0.25);
      this.gains.fire.gain.setTargetAtTime(inside ? 0.16 : 0.015, t, 0.25);
      const rainTarget = wx.weather === 'rain' ? (inside ? 0.07 : 0.18) : 0.0;
      const windTarget = wx.weather === 'snow' ? (inside ? 0.03 : 0.11) : 0.025;
      this.gains.rain.gain.setTargetAtTime(rainTarget, t, 0.25);
      this.gains.wind.gain.setTargetAtTime(windTarget, t, 0.25);
      this._lastInside = inside;
      this._lastNight = (wx.sun_elev !== undefined ? wx.sun_elev < -0.05 : false);
      const calls = s.recent_calls || [];
      for (const ev of calls) {
        const seq = ev.seq || 0;
        if (seq > this.lastSeq) {
          this.lastSeq = seq;
          if (ev.kind === 'phee') this.playPhee();
          else this.playTrill();
        }
      }
    },
    _ambientPop() {
      if (!this.ctx || !this.enabled) return;
      const now = this.ctx.currentTime;
      if (this._lastInside && Math.random() < 0.45) {
        const o = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        o.type = 'triangle';
        o.frequency.setValueAtTime(900 + Math.random() * 1400, now);
        o.frequency.exponentialRampToValueAtTime(220, now + 0.035);
        g.gain.setValueAtTime(0.06, now);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.04);
        o.connect(g).connect(this.master);
        o.start(now); o.stop(now + 0.045);
      } else if (this._lastNight && Math.random() < 0.35) {
        const o = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        o.type = 'sine';
        o.frequency.setValueAtTime(4200 + Math.random() * 350, now);
        g.gain.setValueAtTime(0.018, now);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
        o.connect(g).connect(this.master);
        o.start(now); o.stop(now + 0.10);
      }
    },
    playPhee() {
      if (!this.ctx || !this.enabled) return;
      const now = this.ctx.currentTime;
      const o = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(2800, now);
      o.frequency.exponentialRampToValueAtTime(3600, now + 0.22);
      o.frequency.exponentialRampToValueAtTime(3250, now + 0.58);
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(0.065, now + 0.06);
      g.gain.exponentialRampToValueAtTime(0.0001, now + 0.62);
      o.connect(g).connect(this.master);
      o.start(now); o.stop(now + 0.64);
    },
    playTrill() {
      if (!this.ctx || !this.enabled) return;
      const now = this.ctx.currentTime;
      const o = this.ctx.createOscillator();
      const lfo = this.ctx.createOscillator();
      const lfoG = this.ctx.createGain();
      const g = this.ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(2350 + Math.random() * 250, now);
      lfo.frequency.value = 26;
      lfoG.gain.value = 180;
      lfo.connect(lfoG).connect(o.frequency);
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(0.055, now + 0.025);
      g.gain.exponentialRampToValueAtTime(0.0001, now + 0.26);
      o.connect(g).connect(this.master);
      o.start(now); lfo.start(now);
      o.stop(now + 0.28); lfo.stop(now + 0.28);
    },
    playToss() {
      if (!this.ctx || !this.enabled) return;
      const now = this.ctx.currentTime;
      const o = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(240, now);
      o.frequency.exponentialRampToValueAtTime(520, now + 0.09);
      g.gain.setValueAtTime(0.09, now);
      g.gain.exponentialRampToValueAtTime(0.0001, now + 0.11);
      o.connect(g).connect(this.master);
      o.start(now); o.stop(now + 0.12);
    },
  };

  function showCamToast(text) {
    camToast.textContent = text;
    camToast.classList.add('show');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => camToast.classList.remove('show'), 1400);
  }
  function labelForView(cam, mpov) {
    if (cam === 'avatar') return 'Avatar · 1st Person HD';
    if (cam === 'avatar_3p') return 'Avatar · 3rd Person';
    const nm = cam.charAt(0).toUpperCase() + cam.slice(1);
    return `${nm} · ${mpov === '1p' ? '1st Person HD' : '3rd Person'}`;
  }
  let dragging = false;
  let lastX = 0, lastY = 0;
  let pendingYaw = 0, pendingPitch = 0, pendingDist = 0;
  let ctrlFlushTimer = null;
  const heldKeys = new Set();
  const heldBtns = new Set();

  function sendControl(payload) {
    return fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).catch(() => {});
  }

  function flushOrbit() {
    ctrlFlushTimer = null;
    if (Math.abs(pendingYaw) > 1e-4 || Math.abs(pendingPitch) > 1e-4 || Math.abs(pendingDist) > 1e-4) {
      const payload = {};
      if (Math.abs(pendingYaw) > 1e-4) payload.orbit_dyaw = pendingYaw;
      if (Math.abs(pendingPitch) > 1e-4) payload.orbit_dpitch = pendingPitch;
      if (Math.abs(pendingDist) > 1e-4) payload.orbit_ddist = pendingDist;
      pendingYaw = 0; pendingPitch = 0; pendingDist = 0;
      sendControl(payload);
    }
  }

  function queueOrbit(dy, dp, dd) {
    pendingYaw += dy; pendingPitch += dp; pendingDist += dd;
    if (!ctrlFlushTimer) ctrlFlushTimer = setTimeout(flushOrbit, 45);
  }

  // Pointer-capture drag-to-orbit (prevents accidental browser pane/image dragging!)
  vp.addEventListener('dragstart', (e) => e.preventDefault());
  vp.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    dragging = true;
    lastX = e.clientX; lastY = e.clientY;
    vp.classList.add('dragging');
    try { vp.setPointerCapture(e.pointerId); } catch (_) {}
    e.preventDefault();
  });
  vp.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    queueOrbit(-dx * 0.0065, dy * 0.0055, 0);
    e.preventDefault();
  });
  function endDrag(e) {
    if (!dragging) return;
    dragging = false;
    vp.classList.remove('dragging');
    try { vp.releasePointerCapture(e.pointerId); } catch (_) {}
  }
  vp.addEventListener('pointerup', endDrag);
  vp.addEventListener('pointercancel', endDrag);
  vp.addEventListener('wheel', (e) => {
    queueOrbit(0, 0, Math.sign(e.deltaY) * 0.45);
    e.preventDefault();
  }, { passive: false });

  // Prevent HUD button taps from initiating viewport drag-to-look
  fsHud.addEventListener('pointerdown', (e) => e.stopPropagation());
  btnFs.addEventListener('pointerdown', (e) => e.stopPropagation());

  function isInFullscreen() {
    return !!(document.fullscreenElement || document.webkitFullscreenElement || vp.classList.contains('vp-fullscreen'));
  }
  function enterFullscreen() {
    fsHud.classList.remove('hud-hidden');
    if (vp.requestFullscreen) {
      vp.requestFullscreen().catch(() => vp.classList.add('vp-fullscreen'));
    } else if (vp.webkitRequestFullscreen) {
      try { vp.webkitRequestFullscreen(); } catch (_) { vp.classList.add('vp-fullscreen'); }
    } else {
      vp.classList.add('vp-fullscreen');
    }
  }
  function exitFullscreen() {
    vp.classList.remove('vp-fullscreen');
    fsHud.classList.remove('hud-hidden');
    if (document.fullscreenElement && document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    } else if (document.webkitFullscreenElement && document.webkitExitFullscreen) {
      try { document.webkitExitFullscreen(); } catch (_) {}
    }
  }
  function toggleFullscreen() {
    if (isInFullscreen()) exitFullscreen(); else enterFullscreen();
  }
  btnFs.addEventListener('click', toggleFullscreen);
  btnFsBar.addEventListener('click', toggleFullscreen);
  btnFsExit.addEventListener('click', exitFullscreen);
  btnFsHide.addEventListener('click', () => fsHud.classList.add('hud-hidden'));
  btnFsRestore.addEventListener('click', () => fsHud.classList.remove('hud-hidden'));

  // Smooth continuous keyboard walking/turning loop (60 ms cadence!)
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    const k = e.key.toLowerCase();
    if (['w', 'a', 's', 'd', 'q', 'e', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) {
      heldKeys.add(k);
      e.preventDefault();
    } else if (k === 'c') {
      cycleCharacter();
    } else if (k === 'x') {
      stateCrouch = !stateCrouch;
      sendControl({ avatar_crouch: stateCrouch });
    } else if (k === 'f' || k === ' ') {
      sendControl({ avatar_wave: true });
      e.preventDefault();
    } else if (k === 'g') {
      tossFruit();
    } else if (k === 'm') {
      SanctuaryAudio.toggle();
    } else if (k === 'v') {
      toggleViewMode();
    } else if (k === 'h' && isInFullscreen()) {
      fsHud.classList.toggle('hud-hidden');
    } else if (k === 'escape' && vp.classList.contains('vp-fullscreen')) {
      exitFullscreen();
    }
  });
  window.addEventListener('keyup', (e) => heldKeys.delete(e.key.toLowerCase()));
  window.addEventListener('blur', () => { heldKeys.clear(); heldBtns.clear(); });

  document.querySelectorAll('button[data-hold]').forEach(btn => {
    const act = btn.dataset.hold;
    const start = (e) => { heldBtns.add(act); e.preventDefault(); };
    const stop = () => heldBtns.delete(act);
    btn.addEventListener('pointerdown', start);
    btn.addEventListener('pointerup', stop);
    btn.addEventListener('pointerleave', stop);
    btn.addEventListener('pointercancel', stop);
  });

  setInterval(() => {
    let strafe = 0, fwd = 0, dz = 0, dyaw = 0;
    const step = 0.22;
    if (heldKeys.has('w') || heldKeys.has('arrowup') || heldBtns.has('fwd')) fwd += step;
    if (heldKeys.has('s') || heldKeys.has('arrowdown') || heldBtns.has('back')) fwd -= step;
    if (heldKeys.has('a') || heldBtns.has('left')) strafe -= step;
    if (heldKeys.has('d') || heldBtns.has('right')) strafe += step;
    if (heldKeys.has('q')) dz -= 0.16;
    if (heldKeys.has('e')) dz += 0.16;
    if (heldKeys.has('arrowleft') || heldBtns.has('turnL')) dyaw += 0.11;
    if (heldKeys.has('arrowright') || heldBtns.has('turnR')) dyaw -= 0.11;
    const p = {};
    if (Math.abs(strafe) > 0 || Math.abs(fwd) > 0 || Math.abs(dz) > 0) p.move = [strafe, fwd, dz];
    if (Math.abs(dyaw) > 0) p.avatar_dyaw = dyaw;
    if (Object.keys(p).length > 0) sendControl(p);
  }, 60);

  function toggleKneel() {
    stateCrouch = !stateCrouch;
    sendControl({ avatar_crouch: stateCrouch });
  }
  function triggerWave() { sendControl({ avatar_wave: true }); }
  function tossFruit() {
    sendControl({ avatar_toss_fruit: true });
    SanctuaryAudio.playToss();
    showCamToast('Tossed a fruit!');
  }
  function toggleDoor() {
    stateDoorOpen = !stateDoorOpen;
    sendControl({ human_door_open: stateDoorOpen });
  }
  function cycleCharacter() {
    const norm = stateCam === 'avatar_3p' ? 'avatar' : stateCam;
    const idx = charRing.indexOf(norm);
    const next = charRing[(idx + 1) % charRing.length];
    if (next === 'avatar') {
      stateCam = stateMpov === '1p' ? 'avatar' : 'avatar_3p';
      sendControl({ camera_mode: stateCam });
    } else {
      stateCam = next;
      sendControl({ camera_mode: next, marmoset_pov: stateMpov });
    }
    document.querySelectorAll('button[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === stateCam));
    showCamToast(labelForView(stateCam, stateMpov));
  }
  function toggleViewMode() {
    if (stateCam === 'avatar') {
      stateCam = 'avatar_3p';
      stateMpov = '3p';
      sendControl({ camera_mode: 'avatar_3p', marmoset_pov: '3p' });
    } else if (stateCam === 'avatar_3p') {
      stateCam = 'avatar';
      stateMpov = '1p';
      sendControl({ camera_mode: 'avatar', marmoset_pov: '1p' });
    } else {
      stateMpov = stateMpov === '1p' ? '3p' : '1p';
      if (!marmosetCams.has(stateCam)) stateCam = 'momo';
      sendControl({ camera_mode: stateCam, marmoset_pov: stateMpov });
    }
    document.querySelectorAll('button[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === stateCam));
    showCamToast(labelForView(stateCam, stateMpov));
  }
  btnKneel.addEventListener('click', toggleKneel);
  fsKneel.addEventListener('click', toggleKneel);
  btnWave.addEventListener('click', triggerWave);
  fsWave.addEventListener('click', triggerWave);
  btnToss.addEventListener('click', tossFruit);
  fsToss.addEventListener('click', tossFruit);
  btnSound.addEventListener('click', () => SanctuaryAudio.toggle());
  fsSound.addEventListener('click', () => SanctuaryAudio.toggle());
  fsDoor.addEventListener('click', toggleDoor);
  btnMpov.addEventListener('click', toggleViewMode);
  fsMpov.addEventListener('click', toggleViewMode);

  document.querySelectorAll('button[data-cam]').forEach(btn => {
    btn.addEventListener('click', () => {
      stateCam = btn.dataset.cam;
      if (stateCam === 'avatar') stateMpov = '1p';
      else if (stateCam === 'avatar_3p') stateMpov = '3p';
      document.querySelectorAll('button[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === stateCam));
      sendControl({ camera_mode: stateCam });
      if (marmosetCams.has(stateCam) || stateCam === 'avatar' || stateCam === 'avatar_3p') {
        showCamToast(labelForView(stateCam, stateMpov));
      }
    });
  });
  document.querySelectorAll('button[data-tod]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('button[data-tod]').forEach(b => b.classList.toggle('active', b.dataset.tod === btn.dataset.tod));
      sendControl({ time_of_day: btn.dataset.tod });
    });
  });
  todSlider.addEventListener('input', () => {
    document.querySelectorAll('button[data-tod]').forEach(b => b.classList.remove('active'));
    sendControl({ time_phase: parseFloat(todSlider.value) });
  });
  document.querySelectorAll('button[data-wx]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('button[data-wx]').forEach(b => b.classList.toggle('active', b.dataset.wx === btn.dataset.wx));
      sendControl({ weather_mode: btn.dataset.wx });
    });
  });
  btnDoor.addEventListener('click', toggleDoor);
  const cycleOpts = [900, 300, 120];
  let cycleIdx = 0;
  btnCycle.addEventListener('click', () => {
    cycleIdx = (cycleIdx + 1) % cycleOpts.length;
    sendControl({ day_length_sec: cycleOpts[cycleIdx] });
  });
  btnPause.addEventListener('click', () => {
    statePaused = !statePaused;
    sendControl({ paused: statePaused });
  });

  // Smooth non-overlapping double-buffered frame loop
  function pumpFrame(imgEl, url, delayMs) {
    const loader = new Image();
    loader.onload = () => {
      imgEl.src = loader.src;
      setTimeout(() => pumpFrame(imgEl, url, delayMs), delayMs);
    };
    loader.onerror = () => setTimeout(() => pumpFrame(imgEl, url, 250), 250);
    loader.src = url + '?t=' + Date.now();
  }
  pumpFrame(vpImg, '/frame.jpg', 55);
  pumpFrame(eyesImg, '/eyes.jpg', 120);

  async function pollState() {
    try {
      const res = await fetch('/api/state', { cache: 'no-store' });
      const s = await res.json();
      document.getElementById('b-engine').textContent = s.engine || 'Isaac Sim 6.3';
      document.getElementById('b-fps').textContent = (s.fps ?? 0).toFixed(1) + ' FPS';
      document.getElementById('b-vram').textContent = 'VRAM ' + Math.round(s.vram_used_mb || 0) + ' MiB';
      const wx = s.weather || {};
      const tempClass = (c) => c < 10 ? 'temp-cold' : (c < 17 ? 'temp-cool' : (c < 24 ? 'temp-mild' : 'temp-warm'));
      const toF = (c) => Math.round(c * 9 / 5 + 32);
      const tOut = (wx.outdoor_temp_c ?? 21.0);
      const tIn = (wx.indoor_temp_c ?? 26.2);
      document.getElementById('b-weather').textContent = (wx.weather || 'clear').toUpperCase();
      const bTempOut = document.getElementById('b-temp-out');
      bTempOut.textContent = `Out: ${tOut.toFixed(1)}°C (${toF(tOut)}°F)`;
      bTempOut.className = `badge ${tempClass(tOut)}`;
      const bTempIn = document.getElementById('b-temp-in');
      bTempIn.textContent = `Cabin: ${tIn.toFixed(1)}°C (${toF(tIn)}°F)`;
      bTempIn.className = `badge ${tempClass(tIn)}`;
      const bb = document.getElementById('b-brains');
      bb.textContent = s.brains_connected ? '4 Brains Live' : 'Brains: Standby';
      bb.className = s.brains_connected ? 'badge live' : 'badge warn';

      if (s.controls) {
        stateCam = s.controls.camera_mode || 'visitor';
        stateMpov = s.controls.marmoset_pov || '3p';
        document.querySelectorAll('button[data-cam]').forEach(b => {
          b.classList.toggle('active', b.dataset.cam === stateCam);
        });
        const is1p = stateMpov === '1p';
        btnMpov.className = is1p ? 'active' : '';
        btnMpov.textContent = is1p ? 'Marmoset POV: 1st Person (HD)' : 'Marmoset POV: 3rd Person';
        fsMpov.className = is1p ? 'active' : '';
        fsMpov.textContent = is1p ? 'POV: 1P HD' : 'POV: 3P';
        if (stateCam === 'avatar' || stateCam === 'avatar_3p') {
          vpHint.textContent = 'Avatar POV · Drag to look · WASD walk · Arrows turn · X kneel · F wave · C character · V 1P/3P';
        } else if (marmosetCams.has(stateCam)) {
          const nm = stateCam.charAt(0).toUpperCase() + stateCam.slice(1);
          vpHint.textContent = is1p
            ? `${nm} · 1st Person Full HD (1920×1080) · C character · V 3rd Person`
            : `${nm} · 3rd Person · Drag to orbit · C character · V 1st Person HD`;
        } else {
          vpHint.textContent = 'Drag to orbit · Scroll to zoom · WASD/QE pan · C character · V 1P/3P';
        }
        stateCrouch = !!s.controls.avatar_crouch;
        btnKneel.className = stateCrouch ? 'active' : '';
        btnKneel.textContent = stateCrouch ? 'Stand Up (X)' : 'Kneel (X)';
        fsKneel.className = stateCrouch ? 'active' : '';
        fsKneel.textContent = stateCrouch ? 'Stand (X)' : 'Kneel (X)';
        stateDoorOpen = !!s.controls.human_door_open;
        btnDoor.textContent = stateDoorOpen ? 'Human Door: Open' : 'Human Door: Closed';
        btnDoor.className = stateDoorOpen ? 'door-open' : '';
        fsDoor.textContent = stateDoorOpen ? 'Door: Open' : 'Door: Closed';
        fsDoor.className = stateDoorOpen ? 'door-open' : '';
        statePaused = !!s.controls.paused;
        btnPause.textContent = statePaused ? 'Resume' : 'Pause';
        btnPause.className = statePaused ? 'active' : '';
        if (s.controls.time_of_day !== 'manual' && wx.phase !== undefined) {
          todSlider.value = wx.phase;
        }
        if (s.controls.day_length_sec) {
          const mins = Math.round(s.controls.day_length_sec / 60);
          btnCycle.textContent = `Cycle: ${mins}m`;
        }
      }
      document.getElementById('fs-status').textContent =
        `${(s.fps ?? 0).toFixed(1)} FPS · ${(wx.weather || 'clear').toUpperCase()}`;
      const fsTempOut = document.getElementById('fs-temp-out');
      fsTempOut.textContent = `Out ${Math.round(tOut)}°C / ${toF(tOut)}°F`;
      fsTempOut.className = `badge ${tempClass(tOut)}`;
      const fsTempIn = document.getElementById('fs-temp-in');
      fsTempIn.textContent = `Cabin ${Math.round(tIn)}°C / ${toF(tIn)}°F`;
      fsTempIn.className = `badge ${tempClass(tIn)}`;
      if (s.caregiver) {
        const cg = s.caregiver;
        const posTxt = `${cg.crouching ? 'Kneeling' : 'Standing'}${cg.inside_cabin ? ' · Cabin' : ''} (${cg.x}, ${cg.y})`;
        document.getElementById('b-avatar').textContent = posTxt;
        document.getElementById('fs-avatar').textContent = posTxt;
      }

      SanctuaryAudio.update(s);
      const al = document.getElementById('agent-list');
      al.innerHTML = (s.agents || []).map(a => `
        <div class="agent-card">
          <div class="agent-head"><span>${a.name}${a.social_call ? ' · <b>' + a.social_call.toUpperCase() + '!</b>' : ''}</span><span class="tag">${a.behavior || a.action}</span></div>
          <div class="agent-meta">
            <span>Temp: <b>${a.ambient_temp_c}°C</b></span>
            <span>Shelter: <b>${a.under_roof ? 'Inside' : 'Outside'}</b></span>
            <span>Wetness: <b>${Math.round((a.coat_wetness || 0) * 100)}%</b></span>
            <span>Fruits: <b>${a.fruits_eaten}</b></span>
            <span>Drinks: <b>${a.drinks}</b></span>
            <span>Calls: <b>${a.social_calls ?? 0}</b></span>
          </div>
        </div>
      `).join('');
    } catch (_) {}
    setTimeout(pollState, 350);
  }
  pollState();
})();
</script>
</body>
</html>
"""


class _PortalHTTPHandler(BaseHTTPRequestHandler):
    bridge: PortalBridge
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            self._send_bytes(_INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/frame.jpg":
            self._send_bytes(self.bridge.get_frame_jpg(), "image/jpeg")
        elif path == "/eyes.jpg":
            self._send_bytes(self.bridge.get_eyes_jpg(), "image/jpeg")
        elif path == "/api/state":
            raw = json.dumps(self.bridge.get_state()).encode("utf-8")
            self._send_bytes(raw, "application/json")
        else:
            self._send_bytes(b"not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/api/control":
            self._send_bytes(b"not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 16_384))
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(payload, dict):
                raise ValueError("expected JSON object")
            updated = self.bridge.apply_control(payload)
            self._send_bytes(json.dumps({"ok": True, "controls": updated}).encode("utf-8"), "application/json")
        except Exception as exc:
            err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
            self._send_bytes(err, "application/json", HTTPStatus.BAD_REQUEST)


class SanctuaryPortalHTTPServer:
    """Threaded stdlib HTTP server exposing the live Isaac Sim 6.3 Sanctuary UI."""

    def __init__(self, bridge: PortalBridge, *, host: str = "0.0.0.0", port: int = 8767) -> None:
        self.bridge = bridge

        class _BoundHandler(_PortalHTTPHandler):
            pass

        _BoundHandler.bridge = bridge
        self._httpd = ThreadingHTTPServer((host, port), _BoundHandler)
        self._httpd.daemon_threads = True
        self.host = str(host)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)
