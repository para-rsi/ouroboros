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
Usage: install_housekeeper_timer.sh [--verify-only | --install | --uninstall | --status] [--execute-cleanup] [--tech-memory-mode off|deterministic|llm|agent] [--llm-endpoint URL] [--llm-model MODEL] [--llm-timeout-sec SEC]

Options:
  --verify-only                 Render temporary copies and validate unit syntax with systemd-analyze verify (no install).
  --install                     Install units into ~/.config/systemd/user, reload daemon, and enable --now the timer.
  --uninstall                   Stop/disable timer, remove installed units, and reload daemon.
  --status                      Print systemctl --user status for timer and service.
  --execute-cleanup             (Only with --install) Enable live 7-day SHA-verified cleanup instead of --cleanup-dry-run.
  --tech-memory-mode MODE       Technical memory mode: deterministic (default, offline rollback), agent (read-only tree editor via ~/.local/bin/codex or TRAJECTORY_OPS_AGENT_CMD; fails closed to existing valid generation or host-only summary without legacy fallback), off (host-only), or llm (legacy read-only organizer rollback).
  --llm-endpoint URL            OpenAI-compatible non-AGY endpoint URL (only with --tech-memory-mode llm).
  --llm-model MODEL             Model name (only with --tech-memory-mode llm).
  --llm-timeout-sec SEC         Wall-clock timeout in seconds (only with --tech-memory-mode llm; default: 180).

Examples (future switch & rollback; verify before install):
  # Future switch to agent mode (dry-run cleanup):
  install_housekeeper_timer.sh --verify-only --tech-memory-mode agent
  install_housekeeper_timer.sh --install --tech-memory-mode agent
  # Host-only off mode (skips technical memory synthesizer):
  install_housekeeper_timer.sh --verify-only --tech-memory-mode off
  # Explicit rollback to legacy llm mode (matches current live service):
  install_housekeeper_timer.sh --install --tech-memory-mode llm --llm-endpoint http://172.28.4.3:4000/v1/chat/completions --llm-model phanrouter-PR-O-6.2-sol --llm-timeout-sec 180
  # Explicit rollback to offline deterministic mode:
  install_housekeeper_timer.sh --install --tech-memory-mode deterministic
EOF
}

validate_llm_args() {
  local ep="$1"
  local mod="$2"
  local to="$3"
  if [[ -n "${ep}" ]]; then
    if [[ ! "${ep}" =~ ^https?://[A-Za-z0-9._:/?\&=+-]+$ ]]; then
      echo "Invalid --llm-endpoint (must be a clean http(s) URL without whitespace/quotes/specifiers): ${ep}" >&2
      exit 2
    fi
  fi
  if [[ -n "${mod}" ]]; then
    if [[ ! "${mod}" =~ ^[A-Za-z0-9._:/@-]+$ ]]; then
      echo "Invalid --llm-model (unsafe characters rejected): ${mod}" >&2
      exit 2
    fi
  fi
  if [[ -n "${to}" ]]; then
    if [[ ! "${to}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || ! awk "BEGIN { exit !(${to} > 0) }"; then
      echo "Invalid --llm-timeout-sec (must be a positive number): ${to}" >&2
      exit 2
    fi
  fi
}

render_service() {
  local dst="$1"
  local cleanup_flag="$2"
  local tm_mode="$3"
  local llm_ep="$4"
  local llm_mod="$5"
  local llm_to="$6"
  local llm_args=""
  if [[ "${tm_mode}" == "llm" ]]; then
    if [[ -n "${llm_ep}" ]]; then
      llm_args+=" --llm-endpoint \"${llm_ep}\""
    fi
    if [[ -n "${llm_mod}" ]]; then
      llm_args+=" --llm-model \"${llm_mod}\""
    fi
    if [[ -n "${llm_to}" ]]; then
      llm_args+=" --llm-timeout-sec \"${llm_to}\""
    fi
  fi
  {
    cat <<EOF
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
EOF
    if [[ "${tm_mode}" == "llm" ]]; then
      echo "EnvironmentFile=-%h/.config/rsi-secrets/rsi-lab-kaggle-provider.env"
    fi
    cat <<EOF
ExecStart="${PYTHON_BIN}" -m trajectory_ops.cli housekeep --lane live --bwlimit 50000 --tech-memory-mode "${tm_mode}"${llm_args} ${cleanup_flag}
StandardOutput=journal
StandardError=journal
TimeoutStartSec=1800
EOF
  } > "${dst}"
  chmod 0600 "${dst}"
}

ACTION=""
CLEANUP_FLAG="--cleanup-dry-run"
TECH_MEMORY_MODE="${TRAJECTORY_OPS_TECH_MEMORY_MODE:-deterministic}"
LLM_ENDPOINT="${TRAJECTORY_OPS_LLM_ENDPOINT:-}"
LLM_MODEL="${TRAJECTORY_OPS_LLM_MODEL:-}"
LLM_TIMEOUT_SEC="${TRAJECTORY_OPS_LLM_TIMEOUT_SEC:-}"
LLM_CLI_SPECIFIED=0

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
    --tech-memory-mode)
      [[ $# -ge 2 ]] || { echo "Missing value for --tech-memory-mode" >&2; exit 2; }
      TECH_MEMORY_MODE="$2"
      shift 2
      ;;
    --llm-endpoint)
      [[ $# -ge 2 ]] || { echo "Missing value for --llm-endpoint" >&2; exit 2; }
      LLM_ENDPOINT="$2"
      LLM_CLI_SPECIFIED=1
      shift 2
      ;;
    --llm-model)
      [[ $# -ge 2 ]] || { echo "Missing value for --llm-model" >&2; exit 2; }
      LLM_MODEL="$2"
      LLM_CLI_SPECIFIED=1
      shift 2
      ;;
    --llm-timeout-sec)
      [[ $# -ge 2 ]] || { echo "Missing value for --llm-timeout-sec" >&2; exit 2; }
      LLM_TIMEOUT_SEC="$2"
      LLM_CLI_SPECIFIED=1
      shift 2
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

case "${TECH_MEMORY_MODE}" in
  off|deterministic|llm|agent) ;;
  *)
    echo "Unsupported --tech-memory-mode: ${TECH_MEMORY_MODE} (expected one of: off, deterministic, llm, agent)" >&2
    exit 2
    ;;
esac

if [[ "${TECH_MEMORY_MODE}" == "llm" ]]; then
  validate_llm_args "${LLM_ENDPOINT}" "${LLM_MODEL}" "${LLM_TIMEOUT_SEC}"
else
  if [[ "${LLM_CLI_SPECIFIED}" -eq 1 ]]; then
    echo "Options --llm-endpoint/--llm-model/--llm-timeout-sec are only valid with --tech-memory-mode llm (got: ${TECH_MEMORY_MODE})" >&2
    exit 2
  fi
  LLM_ENDPOINT=""
  LLM_MODEL=""
  LLM_TIMEOUT_SEC=""
fi

if [[ -z "${ACTION}" ]]; then
  usage >&2
  exit 2
fi

case "${ACTION}" in
  --verify-only)
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    chmod 0700 "${TMP_DIR}"
    render_service "${TMP_DIR}/${SERVICE_NAME}" "${CLEANUP_FLAG}" "${TECH_MEMORY_MODE}" "${LLM_ENDPOINT}" "${LLM_MODEL}" "${LLM_TIMEOUT_SEC}"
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
    # Render and verify in a private temporary directory FIRST — never overwrite live units before verify passes!
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    chmod 0700 "${TMP_DIR}"
    render_service "${TMP_DIR}/${SERVICE_NAME}" "${CLEANUP_FLAG}" "${TECH_MEMORY_MODE}" "${LLM_ENDPOINT}" "${LLM_MODEL}" "${LLM_TIMEOUT_SEC}"
    cp "${SCRIPT_DIR}/${TIMER_NAME}" "${TMP_DIR}/${TIMER_NAME}"
    chmod 0600 "${TMP_DIR}/${TIMER_NAME}"
    systemd-analyze --user verify "${TMP_DIR}/${SERVICE_NAME}" "${TMP_DIR}/${TIMER_NAME}"
    mkdir -p "${USER_SYSTEMD_DIR}"
    chmod 0700 "${USER_SYSTEMD_DIR}"
    TMP_SVC="${USER_SYSTEMD_DIR}/.${SERVICE_NAME}.tmp.$$"
    TMP_TMR="${USER_SYSTEMD_DIR}/.${TIMER_NAME}.tmp.$$"
    cp "${TMP_DIR}/${SERVICE_NAME}" "${TMP_SVC}"
    cp "${TMP_DIR}/${TIMER_NAME}" "${TMP_TMR}"
    chmod 0600 "${TMP_SVC}" "${TMP_TMR}"
    mv -f "${TMP_SVC}" "${USER_SYSTEMD_DIR}/${SERVICE_NAME}"
    mv -f "${TMP_TMR}" "${USER_SYSTEMD_DIR}/${TIMER_NAME}"
    systemctl --user daemon-reload
    systemctl --user enable --now "${TIMER_NAME}"
    echo "Installed and enabled ${TIMER_NAME} (cleanup mode: ${CLEANUP_FLAG}, tech_memory_mode: ${TECH_MEMORY_MODE})"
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
