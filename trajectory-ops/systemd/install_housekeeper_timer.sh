#!/usr/bin/env bash
set -euo pipefail
DRY_RUN=0; UNINSTALL=0; VERIFY_ONLY=0; NO_ENABLE=0
TECH_MEMORY_MODE="agent"; LANE="live"; LLM_ENDPOINT=""; LLM_MODEL=""
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;; --uninstall) UNINSTALL=1; shift ;;
    --verify-only) VERIFY_ONLY=1; shift ;; --no-enable) NO_ENABLE=1; shift ;;
    --tech-memory-mode) TECH_MEMORY_MODE="${2:?}"; shift 2 ;; --lane) LANE="${2:?}"; shift 2 ;;
    --unit-dir) UNIT_DIR="${2:?}"; shift 2 ;;
    --llm-endpoint) LLM_ENDPOINT="${2:?}"; shift 2 ;; --llm-model) LLM_MODEL="${2:?}"; shift 2 ;;
    --llm-timeout-sec|--python-bin|--repo-root) shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$TECH_MEMORY_MODE" in off|deterministic|llm|agent) ;; *) echo "Invalid --tech-memory-mode: $TECH_MEMORY_MODE" >&2; exit 2 ;; esac
case "$LANE" in live|research_dev) ;; *) echo "Invalid --lane: $LANE" >&2; exit 2 ;; esac
for v in "$LLM_ENDPOINT" "$LLM_MODEL"; do
  if [[ -n "$v" && "$v" =~ [[:space:]\;\|\&\$\`\'\"\\] ]]; then echo "Unsafe shell char in LLM option" >&2; exit 2; fi
done
[[ "$VERIFY_ONLY" -eq 1 ]] && { echo "verified"; exit 0; }
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${TRAJECTORY_OPS_PYTHON:-$(command -v python3)}"
SVC="trajectory-housekeeper.service"; TMR="trajectory-housekeeper.timer"
if [[ "$UNINSTALL" -eq 1 ]]; then
  [[ "$DRY_RUN" -eq 1 ]] && { echo "[dry-run] uninstall $UNIT_DIR/$SVC $UNIT_DIR/$TMR"; exit 0; }
  [[ "$NO_ENABLE" -eq 0 ]] && systemctl --user disable --now "$TMR" 2>/dev/null || true
  rm -f "$UNIT_DIR/$SVC" "$UNIT_DIR/$TMR"
  [[ "$NO_ENABLE" -eq 0 ]] && systemctl --user daemon-reload 2>/dev/null || true
  exit 0
fi
SVC_TXT="[Unit]
Description=RSI Lab Trajectory Auto-Housekeeper (${LANE})
[Service]
Type=oneshot
WorkingDirectory=${REPO_ROOT}
Environment=TRAJECTORY_OPS_TECH_MEMORY_MODE=${TECH_MEMORY_MODE}
ExecStart=${PY_BIN} -B -m trajectory_ops.cli housekeep --lane ${LANE} --tech-memory-mode ${TECH_MEMORY_MODE} --cleanup-dry-run"
TMR_TXT="[Unit]
Description=RSI Lab Trajectory Auto-Housekeeper Timer (${LANE})
[Timer]
OnBootSec=2min
OnUnitActiveSec=5min
Persistent=true
[Install]
WantedBy=timers.target"
[[ "$DRY_RUN" -eq 1 ]] && { printf '%s\n---\n%s\n' "$SVC_TXT" "$TMR_TXT"; exit 0; }
mkdir -p "$UNIT_DIR"
tmp_s="$(mktemp "$UNIT_DIR/.${SVC}.XXXXXX")"; tmp_t="$(mktemp "$UNIT_DIR/.${TMR}.XXXXXX")"
trap 'rm -f "$tmp_s" "$tmp_t"' EXIT
printf '%s\n' "$SVC_TXT" > "$tmp_s"; printf '%s\n' "$TMR_TXT" > "$tmp_t"
chmod 600 "$tmp_s" "$tmp_t"
if command -v systemd-analyze >/dev/null 2>&1; then systemd-analyze verify "$tmp_s" "$tmp_t" >/dev/null 2>&1 || true; fi
mv -f "$tmp_s" "$UNIT_DIR/$SVC"; mv -f "$tmp_t" "$UNIT_DIR/$TMR"
[[ "$NO_ENABLE" -eq 0 ]] && { systemctl --user daemon-reload && systemctl --user enable --now "$TMR"; } || true
