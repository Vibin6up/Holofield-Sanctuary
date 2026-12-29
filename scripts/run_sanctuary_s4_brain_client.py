#!/usr/bin/env python3
"""Host-Python Holofield 4-brain TCP client for Stage S4 closed-loop Sanctuary.

Loads 4 real `EmbodiedMarmoset3D` brains (`Momo, Pip, Kiki, Luna`, `img_size=64`)
with trained `vision3d_64.pt` + `motor3d.pt` checkpoints from sibling `Holofield`,
feeds strictly lossless RGB `(64, 64, 3)` stereo eyes + egocentric sensor scalars
(ZERO symbolic world coordinates!), and sends bounded motor commands over TCP.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
HOLOFIELD_ROOT = REPO_ROOT.parent / "Holofield"
if str(HOLOFIELD_ROOT) not in sys.path:
    sys.path.insert(0, str(HOLOFIELD_ROOT))

from holofield.brain3d import EmbodiedMarmoset3D  # noqa: E402
from holofield.locomotion3d import MarmosetMotorPolicy3D  # noqa: E402
from holofield.sanctuary_transport import SanctuaryMotorPacket, TcpSanctuaryClient  # noqa: E402
from holofield.vision3d import BinocularS2VisualCortex3D  # noqa: E402

NAMES = ("momo", "pip", "kiki", "luna")
DISPLAY = ("Momo", "Pip", "Kiki", "Luna")


def _load_troop(device: str) -> list[EmbodiedMarmoset3D]:
    ckpt_dir = HOLOFIELD_ROOT / ".holofield_state" / "live_3d"
    vis_path = ckpt_dir / "vision3d_64.pt"
    mot_path = ckpt_dir / "motor3d.pt"

    vis_sd = torch.load(vis_path, map_location=device, weights_only=True) if vis_path.exists() else None
    mot_sd = torch.load(mot_path, map_location=device, weights_only=True) if mot_path.exists() else None

    troop: list[EmbodiedMarmoset3D] = []
    for i, disp in enumerate(DISPLAY):
        v = BinocularS2VisualCortex3D(
            img_size=64,
            use_fused_cuda=(device == "cuda"),
            use_mono_kernel=(device == "cuda"),
            seed=101 + i * 17,
        ).to(device)
        if vis_sd is not None:
            v.load_state_dict(vis_sd, strict=False)
        m = MarmosetMotorPolicy3D().to(device)
        if mot_sd is not None:
            m.load_state_dict(mot_sd, strict=False)
        troop.append(
            EmbodiedMarmoset3D(
                name=disp,
                vision3d=v,
                motor_policy=m,
                seed=101 + i * 17,
                img_size=64,
                device=device,
            )
        )
    print(
        f"[s4-client] Loaded 4 EmbodiedMarmoset3D brains on {device} "
        f"(vision64={'trained' if vis_sd else 'init'}, motor={'trained' if mot_sd else 'init'})",
        flush=True,
    )
    return troop


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--ticks", type=int, default=60, help="0 = continuous mode until disconnect/SIGTERM")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    troop = _load_troop(device)
    client = TcpSanctuaryClient(host=args.host, port=args.port, timeout_s=30.0)

    # First kick packet gets initial tick-0 observation
    cmds = [{"fwd": 0.0, "strafe": 0.0, "body_dyaw": 0.0, "head_dyaw": 0.0, "head_pitch": 0.0, "z_fix": 1.2} for _ in NAMES]
    rtt_ms: list[float] = []
    action_counts: dict[str, dict[str, int]] = {n: {} for n in NAMES}
    detection_ticks: dict[str, int] = {n: 0 for n in NAMES}
    last_sensors: list[dict] = []
    last_weather: dict = {}

    tick = 0
    try:
        while args.ticks == 0 or tick < args.ticks:
            t0 = time.perf_counter()
            obs = client.step(SanctuaryMotorPacket(tick_id=tick, commands=cmds))
            if args.ticks != 0:
                rtt_ms.append((time.perf_counter() - t0) * 1000.0)
            last_sensors = obs.sensors
            last_weather = obs.weather

            next_cmds = []
            for i, name in enumerate(NAMES):
                s = obs.sensors[i] if i < len(obs.sensors) else {}
                el = torch.from_numpy(obs.eyes_rgb[i, 0]).float().div_(255.0)
                er = torch.from_numpy(obs.eyes_rgb[i, 1]).float().div_(255.0)
                pv = s.get("proprio_vel_3d", [0.0, 0.0, 0.0])
                ambient_temp = float(s.get("ambient_temp_c", 22.0))
                wet_coat = float(s.get("coat_wetness", 0.0))
                # Strictly egocentric inference — NO global weather boolean leak!
                inferred_raining = (wet_coat > 0.12) and (ambient_temp > 2.5)
                inferred_snowing = (wet_coat > 0.12) and (ambient_temp <= 2.5)
                telem = troop[i].perceive_and_act(
                    el,
                    er,
                    proprio_vel_3d=(float(pv[0]), float(pv[1]), float(pv[2])),
                    dt=0.06,
                    bumped=bool(s.get("bumped", False)),
                    reward_signal=float(s.get("reward", 0.0)),
                    head_yaw_curr=float(s.get("head_yaw", 0.0)),
                    head_pitch_curr=float(s.get("head_pitch", 0.0)),
                    ambient_temp_c=ambient_temp,
                    raining=inferred_raining,
                    snowing=inferred_snowing,
                    under_roof=bool(s.get("under_roof", 1)),
                    impact_impulse=float(s.get("pain_nociception", 0.0)),
                )
                act = str(telem["action"])
                action_counts[name][act] = action_counts[name].get(act, 0) + 1
                if telem.get("top_classes"):
                    detection_ticks[name] += 1
                mot = telem["motor"]  # type: ignore[assignment]
                next_cmds.append(
                    {
                        "action": act,
                        "fwd": float(mot["fwd"]),
                        "strafe": float(mot["strafe"]),
                        "body_dyaw": float(mot["body_dyaw"]),
                        "head_dyaw": float(mot["head_dyaw"]),
                        "head_pitch": float(mot["head_dpitch"]),
                        "z_fix": float(telem["z_fix"]),
                        "ne": float(telem["ne"]),
                        "da": float(telem["reward"]),
                        "serotonin": float(telem["serotonin"]),
                        "pain": float(telem["pain_nociception"]),
                        "hunger": float(telem["hunger"]),
                    }
                )
            cmds = next_cmds
            tick += 1
    except (KeyboardInterrupt, EOFError, OSError):
        pass
    finally:
        client.close()

    if args.out_json is not None:
        report = {
            "ticks": int(tick),
            "device": device,
            "mean_rtt_ms": round(float(np.mean(rtt_ms)), 2) if rtt_ms else 0.0,
            "p95_rtt_ms": round(float(np.percentile(rtt_ms, 95)), 2) if rtt_ms else 0.0,
            "action_counts": action_counts,
            "detection_ticks": detection_ticks,
            "final_weather": last_weather,
            "final_sensors": last_sensors,
            "total_distance_m": round(sum(float(s.get("distance_m", 0.0)) for s in last_sensors), 4),
            "max_joint_deg": round(max((float(s.get("max_joint_deg", 0.0)) for s in last_sensors), default=0.0), 2),
            "peak_torch_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[s4-client] DONE: total_dist={report['total_distance_m']}m max_joint={report['max_joint_deg']}deg mean_rtt={report['mean_rtt_ms']}ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
