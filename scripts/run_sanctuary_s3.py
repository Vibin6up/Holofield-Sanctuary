#!/usr/bin/env python3
"""CLI entrypoint for Stage S3 NVIDIA Isaac Sim 5.1 Sanctuary snapshots & streaming."""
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

from sanctuary.isaac_runtime import GEN_DIR, run_s3  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage S3 Isaac Sim 5.1 Sanctuary.")
    parser.add_argument("--usdc", type=Path, default=GEN_DIR / "sanctuary_world.usdc")
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--serve-shm", default=None)
    parser.add_argument("--serve-tcp", default=None)
    parser.add_argument("--max-ticks", type=int, default=0)
    args = parser.parse_args()
    run_s3(
        args.usdc,
        snapshot_dir=args.snapshot_dir,
        serve_shm=args.serve_shm,
        serve_tcp=args.serve_tcp,
        max_ticks=args.max_ticks,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
