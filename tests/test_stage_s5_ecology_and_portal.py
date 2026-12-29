"""Stage S5 / Wave B verification gates: ecology, watertight stream, renders & portal HTTP API."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom

from sanctuary.portal_server import PortalBridge, SanctuaryPortalHTTPServer

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = REPO_ROOT / "assets" / "generated"
TEX_DIR = GEN_DIR / "textures"
USDC_PATH = GEN_DIR / "sanctuary_world.usdc"
RENDER_DIR = GEN_DIR / "s3_renders"


def test_s5_01_wave_b_usd_prims_and_textures() -> None:
    for fname in ("water_ripples_nor.jpg", "hearth_rug_diff.jpg", "butterfly_wing.png"):
        p = TEX_DIR / fname
        assert p.exists() and p.stat().st_size > 1_500, f"Missing baked Wave B texture {p}"

    stage = Usd.Stage.Open(str(USDC_PATH))
    assert stage is not None

    # Watertight 6-vert U-shaped stream bed + shoreline foam + showcase camera
    bed = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Environment/Stream/StreamBed"))
    assert bed.GetPrim().IsValid()
    pts = bed.GetPointsAttr().Get()
    assert pts is not None and len(pts) == 57 * 6, f"Expected 57x6=342 U-channel bed verts, got {len(pts or [])}"

    required_prims = (
        "/World/Cameras/StreamShowcaseCam",
        "/World/Environment/Stream/ShoreFoam_L",
        "/World/Environment/Stream/ShoreFoam_R",
        "/World/Cabin/HearthRug",
        "/World/Cabin/NestCushion",
        "/World/Cabin/Hearth/FirewoodStack",
        "/World/Cabin/Hearth/HearthTools",
        "/World/Cabin/Hearth/ChimneySmoke",
        "/World/Cabin/ClimbingRamp_South",
        "/World/Cabin/ClimbingRamp_East",
        "/World/Cabin/ClimbingRope",
        "/World/Cabin/EaveGutter",
        "/World/Cabin/Downspout",
        "/World/Cabin/CoirDoormat",
        "/World/Cabin/WindowPlanter",
        "/World/Fauna/Fireflies",
        "/World/Sky/EaveDrips",
    )
    for path in required_prims:
        assert stage.GetPrimAtPath(path).IsValid(), f"Missing Wave B prim {path}"

    for idx in range(3):
        assert stage.GetPrimAtPath(f"/World/Trees/Liana_{idx}").IsValid()
    for idx in range(6):
        assert stage.GetPrimAtPath(f"/World/Props/Fungi_{idx}").IsValid()
    for idx in range(5):
        assert stage.GetPrimAtPath(f"/World/Fauna/Butterfly_{idx}").IsValid()
    for idx in range(2):
        assert stage.GetPrimAtPath(f"/World/Fauna/Dragonfly_{idx}").IsValid()
    for idx in range(6):
        assert stage.GetPrimAtPath(f"/World/Fauna/BarkBeetle_{idx}").IsValid()


def test_s5_02_stream_render_and_budget() -> None:
    stream_path = RENDER_DIR / "sanctuary_stream.png"
    assert stream_path.exists() and stream_path.stat().st_size > 4_000
    arr = np.asarray(Image.open(stream_path).convert("RGB"))
    assert arr.shape == (540, 960, 3)
    assert float(arr.std()) > 10.0, f"Stream render too flat (std={arr.std():.2f})"

    bench = json.loads((RENDER_DIR / "s3_benchmark.json").read_text(encoding="utf-8"))
    assert bench["fps_steady_state"] >= 16.0, f"FPS dropped below budget: {bench['fps_steady_state']}"
    assert 0.0 < bench["vram_used_mb"] < 6500.0, f"VRAM exceeded budget: {bench['vram_used_mb']} MiB"


def test_s5_03_portal_http_server_api() -> None:
    bridge = PortalBridge()
    srv = SanctuaryPortalHTTPServer(bridge, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{srv.port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "setPointerCapture" in html
            assert "Holofield Sanctuary" in html
            assert "b-temp-out" in html
            assert "b-temp-in" in html
            assert "btn-cycle" in html
            assert "btn-mpov" in html
            assert "cycleCharacter" in html
            assert "toggleViewMode" in html
            assert "cam-toast" in html
            assert "btn-toss" in html
            assert "btn-sound" in html
            assert "SanctuaryAudio" in html

        for media_path in ("/frame.jpg", "/eyes.jpg"):
            with urllib.request.urlopen(f"{base}{media_path}", timeout=5) as r:
                assert r.status == 200
                assert r.headers.get("Content-Type", "").startswith("image/jpeg")
                data = r.read()
                assert data[:2] == b"\xff\xd8"

        req = urllib.request.Request(
            f"{base}/api/control",
            data=json.dumps({
                "camera_mode": "stream",
                "weather_mode": "rain",
                "time_of_day": "sunset",
                "human_door_open": True,
                "paused": True,
                "day_length_sec": 300,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            body = json.loads(r.read().decode("utf-8"))
            assert body["ok"] is True

        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
            assert r.status == 200
            state = json.loads(r.read().decode("utf-8"))
            assert "indoor_temp_c" in state["weather"]
            ctrl = state["controls"]
            assert ctrl["camera_mode"] == "stream"
            assert ctrl["weather_mode"] == "rain"
            assert ctrl["time_of_day"] == "sunset"
            assert ctrl["human_door_open"] is True
            assert ctrl["paused"] is True
            assert ctrl["day_length_sec"] == 300.0

        req2 = urllib.request.Request(
            f"{base}/api/control",
            data=json.dumps({"camera_mode": "momo", "marmoset_pov": "1p"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as r:
            assert r.status == 200
            body2 = json.loads(r.read().decode("utf-8"))
            assert body2["controls"]["camera_mode"] == "momo"
            assert body2["controls"]["marmoset_pov"] == "1p"

        req3 = urllib.request.Request(
            f"{base}/api/control",
            data=json.dumps({"avatar_toss_fruit": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=5) as r:
            assert r.status == 200
        assert bridge.consume_avatar_input()["toss_fruit"] is True
    finally:
        srv.close()
