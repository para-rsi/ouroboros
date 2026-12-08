#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
USER_SYSTEMD_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
SERVICE_NAME="trajectory-housekeeper.service"
TIMER_NAME="trajectory-housekeeper.timer"
PYTHON_BIN="${TRAJECTORY_OPS_PYTHON:-$(command -v python3)}"

usage() {
  cat <<'EOF'
Usage: install_housekeeper_timer.sh [--verify-only | --install | --uninstall | --status] [--execute-cleanup]

Options:
  --verify-only      Render temporary copies and validate unit syntax with systemd-analyze verify (no install).
  --install          Install units into ~/.config/systemd/user, reload daemon, and enable --now the timer.
  --uninstall        Stop/disable timer, remove installed units, and reload daemon.
  --status           Print systemctl --user status for timer and service.
  --execute-cleanup  (Only with --install) Enable live 7-day SHA-verified cleanup instead of --cleanup-dry-run.
EOF
}

render_service() {
  local dst="$1"
  local cleanup_flag="$2"
  cat > "${dst}" <<EOF
[Unit]
Description=Trajectory-Ops Low-Priority Auto-Housekeeper (Live Lane: Rescue + Scheme A U-Local + 7-Day Cleanup)
After=network-online.target

[Service]
Type=oneshot
Nice=15
IOSchedulingClass=idle
UMask=0077
WorkingDirectory=${REPO_DIR}
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONPATH=${REPO_DIR}
ExecStart=${PYTHON_BIN} -m trajectory_ops.cli housekeep --lane live --bwlimit 50000 --tech-memory-mode deterministic ${cleanup_flag}
StandardOutput=journal
StandardError=journal
TimeoutStartSec=1800
EOF
  chmod 0600 "${dst}"
}

ACTION=""
CLEANUP_FLAG="--cleanup-dry-run"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify-only|--install|--uninstall|--status)
      ACTION="$1"
      shift
      ;;
    --execute-cleanup)
      CLEANUP_FLAG="--execute-cleanup --cleanup-min-age-days 7"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${ACTION}" ]]; then
  usage >&2
  exit 2
fi

case "${ACTION}" in
  --verify-only)
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    chmod 0700 "${TMP_DIR}"
    render_service "${TMP_DIR}/${SERVICE_NAME}" "${CLEANUP_FLAG}"
    cp "${SCRIPT_DIR}/${TIMER_NAME}" "${TMP_DIR}/${TIMER_NAME}"
    chmod 0600 "${TMP_DIR}/${TIMER_NAME}"
    systemd-analyze --user verify "${TMP_DIR}/${SERVICE_NAME}" "${TMP_DIR}/${TIMER_NAME}"
    echo "OK: systemd-analyze verify passed for ${SERVICE_NAME} and ${TIMER_NAME}"
    ;;
  --install)
    CURRENT_HOST="$(hostname -s 2>/dev/null || hostname)"
    if [[ "${TRAJECTORY_OPS_ALLOW_HOST_OVERRIDE:-0}" != "1" && "${CURRENT_HOST}" != gpu16* && "${CURRENT_HOST}" != *gpu-016* && "${CURRENT_HOST}" != *gpu-16* ]]; then
      echo "Refusing to install housekeeper timer on unauthorized host '${CURRENT_HOST}' (expected gpu16 / ucloud-wlcb-gpu-016; set TRAJECTORY_OPS_ALLOW_HOST_OVERRIDE=1 for controlled testing)." >&2
      exit 2
    fi
    mkdir -p "${USER_SYSTEMD_DIR}"
    chmod 0700 "${USER_SYSTEMD_DIR}"
    render_service "${USER_SYSTEMD_DIR}/${SERVICE_NAME}" "${CLEANUP_FLAG}"
    cp "${SCRIPT_DIR}/${TIMER_NAME}" "${USER_SYSTEMD_DIR}/${TIMER_NAME}"
    chmod 0600 "${USER_SYSTEMD_DIR}/${TIMER_NAME}"
    systemd-analyze --user verify "${USER_SYSTEMD_DIR}/${SERVICE_NAME}" "${USER_SYSTEMD_DIR}/${TIMER_NAME}"
    systemctl --user daemon-reload
    systemctl --user enable --now "${TIMER_NAME}"
    echo "Installed and enabled ${TIMER_NAME} (cleanup mode: ${CLEANUP_FLAG})"
    ;;
  --uninstall)
    systemctl --user disable --now "${TIMER_NAME}" 2>/dev/null || true
    systemctl --user stop "${SERVICE_NAME}" 2>/dev/null || true
    rm -f "${USER_SYSTEMD_DIR}/${TIMER_NAME}" "${USER_SYSTEMD_DIR}/${SERVICE_NAME}"
    systemctl --user daemon-reload
    echo "Uninstalled ${TIMER_NAME} and ${SERVICE_NAME}"
    ;;
  --status)
    systemctl --user status "${TIMER_NAME}" "${SERVICE_NAME}" --no-pager || true
    ;;
esac
