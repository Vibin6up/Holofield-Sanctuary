#!/usr/bin/env python3
"""Single-command orchestrator for Stage S4 live closed-loop 4-brain Isaac Sim rollout."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ticks", type=int, default=60)
    p.add_argument("--snapshot-dir", type=Path, default=REPO_ROOT / "assets" / "generated" / "s4_renders")
    args = p.parse_args()
    args.snapshot_dir.mkdir(parents=True, exist_ok=True)

    isaac_py = REPO_ROOT / ".venv-isaac" / "bin" / "python"
    server_env = os.environ.copy()
    server_env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    server_env["ACCEPT_EULA"] = "Y"
    server_env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    mesa_dir = str(Path.home() / ".local" / "opt" / "blender-4.2.23-linux-x64" / "lib" / "mesa")
    server_env["LD_LIBRARY_PATH"] = f"{mesa_dir}:{server_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    with tempfile.TemporaryDirectory() as tmp:
        ready_file = Path(tmp) / "ready.json"
        client_json = Path(tmp) / "client_report.json"

        srv = subprocess.Popen(
            [
                str(isaac_py),
                str(REPO_ROOT / "scripts" / "run_sanctuary_s4_server.py"),
                "--max-ticks", str(args.ticks),
                "--snapshot-dir", str(args.snapshot_dir),
                "--ready-file", str(ready_file),
            ],
            env=server_env,
        )
        try:
            deadline = time.time() + 120.0
            while not ready_file.exists():
                if srv.poll() is not None:
                    raise RuntimeError(f"Isaac Sim S4 server exited early with code {srv.returncode}")
                if time.time() > deadline:
                    raise TimeoutError("Timed out waiting for Isaac Sim S4 server ready file")
                time.sleep(0.25)

            info = json.loads(ready_file.read_text(encoding="utf-8"))
            print(f"[s4] Connected target {info['host']}:{info['port']}", flush=True)

            cli = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_sanctuary_s4_brain_client.py"),
                    "--host", info["host"],
                    "--port", str(info["port"]),
                    "--ticks", str(args.ticks),
                    "--out-json", str(client_json),
                ],
                check=True,
            )
            _ = cli
            srv.wait(timeout=60.0)
            if srv.returncode != 0:
                raise RuntimeError(f"Isaac Sim S4 server returned {srv.returncode}")

            client_report = json.loads(client_json.read_text(encoding="utf-8"))
            stats_path = args.snapshot_dir / "s4_server_stats.json"
            server_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
            combined = {"client": client_report, "server": server_stats}
            out_path = args.snapshot_dir / "s4_closed_loop_report.json"
            out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
            print(f"[s4] Saved combined report -> {out_path}", flush=True)
        finally:
            if srv.poll() is None:
                srv.terminate()
                try:
                    srv.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    srv.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
