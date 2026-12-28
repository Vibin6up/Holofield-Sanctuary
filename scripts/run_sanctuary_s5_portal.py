#!/usr/bin/env python3
"""Dual-mode launcher for Stage S5 live NVIDIA Isaac Sim 6.3 browser portal.

Usage (orchestrated with 4 live Holofield brains):
    python3 scripts/run_sanctuary_s5_portal.py --http-port 8767 --tcp-port 9876 --with-brains

Internal server mode (called inside `.venv-isaac/bin/python`):
    .venv-isaac/bin/python scripts/run_sanctuary_s5_portal.py --server-only ...
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _run_server_only(args: argparse.Namespace) -> int:
    from sanctuary.isaac_runtime import run_s5_portal

    run_s5_portal(
        args.usdc,
        http_host=args.http_host,
        http_port=args.http_port,
        tcp_host=args.tcp_host,
        tcp_port=args.tcp_port,
        ready_file=args.ready_file,
    )
    return 0


def _run_orchestrator(args: argparse.Namespace) -> int:
    isaac_py = REPO_ROOT / ".venv-isaac" / "bin" / "python"
    server_env = os.environ.copy()
    server_env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    server_env["ACCEPT_EULA"] = "Y"
    server_env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    mesa_dir = str(Path.home() / ".local" / "opt" / "blender-4.2.23-linux-x64" / "lib" / "mesa")
    server_env["LD_LIBRARY_PATH"] = f"{mesa_dir}:{server_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    procs: list[subprocess.Popen] = []

    def _shutdown(signum=None, frame=None) -> None:
        for pr in reversed(procs):
            if pr.poll() is None:
                pr.terminate()
        for pr in reversed(procs):
            try:
                pr.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                pr.kill()

    signal.signal(signal.SIGTERM, lambda s, f: (_shutdown(), sys.exit(0)))
    signal.signal(signal.SIGINT, lambda s, f: (_shutdown(), sys.exit(0)))

    with tempfile.TemporaryDirectory() as tmp:
        ready_file = Path(tmp) / "s5_ready.json"
        srv = subprocess.Popen(
            [
                str(isaac_py),
                str(Path(__file__).resolve()),
                "--server-only",
                "--usdc", str(args.usdc),
                "--http-host", args.http_host,
                "--http-port", str(args.http_port),
                "--tcp-host", args.tcp_host,
                "--tcp-port", str(args.tcp_port),
                "--ready-file", str(ready_file),
            ],
            env=server_env,
        )
        procs.append(srv)

        try:
            deadline = time.time() + 120.0
            while not ready_file.exists():
                if srv.poll() is not None:
                    raise RuntimeError(f"Isaac Sim S5 portal exited early with code {srv.returncode}")
                if time.time() > deadline:
                    raise TimeoutError("Timed out waiting for Isaac Sim S5 portal ready file")
                time.sleep(0.25)

            info = json.loads(ready_file.read_text(encoding="utf-8"))
            print(
                f"[s5] Portal live at HTTP :{info['http_port']} | TCP :{info['tcp_port']} (boot={info['boot_seconds']}s)",
                flush=True,
            )

            if args.with_brains:
                cli = subprocess.Popen(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "run_sanctuary_s4_brain_client.py"),
                        "--host", "127.0.0.1",
                        "--port", str(info["tcp_port"]),
                        "--ticks", "0",
                    ]
                )
                procs.append(cli)
                print("[s5] Attached 4 continuous Holofield EmbodiedMarmoset3D brains", flush=True)

            while srv.poll() is None:
                time.sleep(0.5)
            return int(srv.returncode or 0)
        finally:
            _shutdown()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--usdc", type=Path, default=REPO_ROOT / "assets" / "generated" / "sanctuary_world.usdc")
    p.add_argument("--http-host", default="0.0.0.0")
    p.add_argument("--http-port", type=int, default=8767)
    p.add_argument("--tcp-host", default="0.0.0.0")
    p.add_argument("--tcp-port", type=int, default=9876)
    p.add_argument("--with-brains", action="store_true")
    p.add_argument("--server-only", action="store_true")
    p.add_argument("--ready-file", type=Path, default=None)
    args = p.parse_args()
    return _run_server_only(args) if args.server_only else _run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
