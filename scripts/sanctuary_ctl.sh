#!/usr/bin/env bash
# Simple on-demand GPU start / stop / status control for Holofield-Sanctuary portal.
# Usage:
#   ./scripts/sanctuary_ctl.sh start
#   ./scripts/sanctuary_ctl.sh stop
#   ./scripts/sanctuary_ctl.sh restart
#   ./scripts/sanctuary_ctl.sh status
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
CACHE_DIR="${REPO_ROOT}/.cache"
PID_FILE="${CACHE_DIR}/portal.pid"
LOG_FILE="${CACHE_DIR}/portal.log"
HTTP_PORT="${SANCTUARY_HTTP_PORT:-8767}"
TCP_PORT="${SANCTUARY_TCP_PORT:-9876}"

mkdir -p "${CACHE_DIR}"

lan_ip() {
    local ip
    ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    echo "${ip:-127.0.0.1}"
}

gpu_summary() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw \
            --format=csv,noheader 2>/dev/null || true
    fi
}

is_running() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    pgrep -f "run_sanctuary_s5_portal.py" >/dev/null 2>&1
}

cmd_status() {
    local ip
    ip="$(lan_ip)"
    if is_running; then
        echo "Sanctuary portal: RUNNING"
        echo "  URL: http://${ip}:${HTTP_PORT}/"
        if command -v python3 >/dev/null 2>&1; then
            python3 - <<PY 2>/dev/null || echo "  (API warming up...)"
import json, urllib.request
with urllib.request.urlopen("http://127.0.0.1:${HTTP_PORT}/api/state", timeout=3) as r:
    s = json.loads(r.read().decode("utf-8"))
print(f"  FPS={s.get('fps')} | VRAM={s.get('vram_used_mb')} MiB | Brains={'LIVE' if s.get('brains_connected') else 'standby'}")
w = s.get("weather") or {}
print(f"  Weather={str(w.get('weather','?')).upper()} | Out={w.get('outdoor_temp_c')}C | Cabin={w.get('indoor_temp_c')}C")
PY
        fi
    else
        echo "Sanctuary portal: STOPPED"
    fi
    local gs
    gs="$(gpu_summary)"
    if [[ -n "${gs}" ]]; then
        echo "  GPU: ${gs}"
    fi
}

cmd_stop() {
    echo "Stopping Holofield-Sanctuary portal and freeing GPU..."
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
        rm -f "${PID_FILE}"
    fi
    pkill -TERM -f "run_sanctuary_s4_brain_client.py" 2>/dev/null || true
    pkill -TERM -f "run_sanctuary_s5_portal.py" 2>/dev/null || true

    for _ in $(seq 1 16); do
        if ! pgrep -f "run_sanctuary_s5_portal.py" >/dev/null 2>&1 && \
           ! pgrep -f "run_sanctuary_s4_brain_client.py" >/dev/null 2>&1; then
            break
        fi
        sleep 0.5
    done
    pkill -KILL -f "run_sanctuary_s4_brain_client.py" 2>/dev/null || true
    pkill -KILL -f "run_sanctuary_s5_portal.py" 2>/dev/null || true
    sleep 0.5
    cmd_status
}

cmd_start() {
    if is_running; then
        echo "Holofield-Sanctuary portal is already running."
        cmd_status
        return 0
    fi
    echo "Starting Holofield-Sanctuary portal (1080p Isaac Sim 6.3 + 4 live brains)..."
    cd "${REPO_ROOT}"
    nohup python3 scripts/run_sanctuary_s5_portal.py \
        --http-host 0.0.0.0 \
        --http-port "${HTTP_PORT}" \
        --tcp-host 0.0.0.0 \
        --tcp-port "${TCP_PORT}" \
        --with-brains \
        > "${LOG_FILE}" 2>&1 < /dev/null &
    echo $! > "${PID_FILE}"

    for _ in $(seq 1 90); do
        if ! kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
            echo "Portal exited early. Last log lines:"
            tail -n 30 "${LOG_FILE}" || true
            rm -f "${PID_FILE}"
            return 1
        fi
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${HTTP_PORT}/api/state', timeout=2).read()" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    sleep 2
    cmd_status
    echo "  Log: ${LOG_FILE}"
}

case "${1:-status}" in
    start)   cmd_start ;;
    stop)    cmd_stop ;;
    restart) cmd_stop && cmd_start ;;
    status)  cmd_status ;;
    *)
        echo "Usage: $0 {start|stop|restart|status}" >&2
        exit 2
        ;;
esac
