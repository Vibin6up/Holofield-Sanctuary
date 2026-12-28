#!/usr/bin/env python3
"""Headless Isaac Sim 6.3 TCP server entrypoint for Stage S4 closed-loop troop."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_NVIDIA_ICD = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
if "VK_ICD_FILENAMES" not in os.environ and _NVIDIA_ICD.exists():
    os.environ["VK_ICD_FILENAMES"] = str(_NVIDIA_ICD)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sanctuary.isaac_runtime import GEN_DIR, run_s4_tcp_server  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--usdc", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--max-ticks", type=int, default=60)
    p.add_argument("--snapshot-dir", type=Path, default=None)
    p.add_argument("--ready-file", type=Path, default=None)
    args = p.parse_args()
    run_s4_tcp_server(
        args.usdc,
        host=args.host,
        port=args.port,
        max_ticks=args.max_ticks,
        snapshot_dir=args.snapshot_dir,
        ready_file=args.ready_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
