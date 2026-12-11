"""Single-session autonomous E Agent launcher and alert consumer with strict isolation and guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import time
from typing import Any, Sequence

from .contracts import (
    BOOTSTRAP_PROPOSAL_SCHEMA,
    HOST_RESERVED_FILENAMES,
    RULER_ALERT_KEYS,
    SMOKE_VERIFICATION_SCHEMA,
    VALIDATION_LOCK_DRAFT_SCHEMA,
    VALIDATION_LOCK_DRAFT_STATUS,
    ContractError,
    atomic_write_json,
    scan_candidate_files,
    strict_load_json,
    utc_now_iso,
    validate_bootstrap_proposal,
    validate_prediction,
    validate_ruler_alert,
    validate_safe_id,
    validate_vnext_proposal,
)
from .guard import (
    AnchorLeakageError,
    IsolationViolationError,
    OverfitGuardError,
    ProtectedLockTamperError,
    Rule0ViolationError,
    assert_fresh_prediction_eval_ids,
    assert_isolated_out_dir,
    assert_protected_paths_untouched,
    enforce_lane_policy,
    evaluate_overfit_guard,
    snapshot_protected_paths,
)

DEFAULT_WORKSPACE_ROOT = Path("/mnt/zt/disk4/e-agent-runs")
DEFAULT_AGENT_CMD: tuple[str, ...] = (
    "codex",
    "exec",
    "--skip-git-repo-check",
    "--sandbox",
    "workspace-write",
    "--output-last-message",
    "{last_message_path}",
    "-",
)
DEFAULT_TIMEOUT_SEC = 1800
DEFAULT_MAX_BUDGET_USD = 10.0
DEFAULT_COOLDOWN_SEC = 3600
BUDGET_ENFORCED_MODE = "post_run_cost_check_plus_timeout"
COST_TRACKING_RECEIPT_USD = "receipt_usd"
COST_TRACKING_SUBSCRIPTION_UNMETERED = "subscription_unmetered"
COST_TRACKING_UNREPORTED = "unreported"
STDERR_TAIL_EXCERPT_MAX_CHARS = 1200

_FORBIDDEN_DEFAULT_BINARIES: frozenset[str] = frozenset({"agy", "antigravity"})
_SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_CODEX_PROXY_ENV_KEYS: frozenset[str] = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    }
)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SENSITIVE_ENV_KEY_MARKERS: tuple[str, ...] = ("KEY", "TOKEN", "SECRET", "PASS")
_URL_CREDS_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s:@]+:[^/\s@]+)@")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TOKENS_USED_MULTILINE_RE = re.compile(r"(?im)^\s*tokens\s+used\s*\r?\n\s*([0-9][0-9,]*)\s*$")
_TOKENS_USED_INLINE_RE = re.compile(r"(?im)^\s*(tokens\s+used\s*[:=]\s*([0-9][0-9,]*).*)$")


class AgentExecutionError(RuntimeError):
    """Raised when the single-session E Agent subprocess fails to launch, exits non-zero, or times out."""


class BudgetExceededError(AgentExecutionError):
    """Raised when a backend cost receipt reports total_cost_usd > max_budget_usd."""


class ConcurrentConsumerError(RuntimeError):
    """Raised when another `consume-alerts` process already holds the alerts directory lock."""


@dataclass(frozen=True)
class RunResult:
    e_run_id: str
    mode: str
    lane: str
    task: str
    out_dir: str
    proposal_path: str
    prediction_file: str | None
    prediction_sha256: str | None
    falsification_report_path: str | None
    protected_locks_untouched: bool
    elapsed_sec: float
    agent_cmd: tuple[str, ...]
    max_budget_usd: float
    observed_cost_usd: float | None
    budget_enforced_mode: str = BUDGET_ENFORCED_MODE
    cost_tracking_mode: str = COST_TRACKING_UNREPORTED
    observed_tokens: dict[str, Any] | None = None
    last_message_path: str | None = None
    timed_out_after_deliverables: bool = False
    env_file_loaded: str | None = None
    env_file_keys_count: int = 0
    ruler_id: str | None = None
    candidate_dir: str | None = None
    report_path: str | None = None
    smoke_verification_path: str | None = None
    validation_lock_draft_path: str | None = None
    candidate_files_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.mode == "bootstrap":
            return {
                "e_run_id": self.e_run_id,
                "mode": self.mode,
                "lane": self.lane,
                "task": self.task,
                "ruler_id": self.ruler_id,
                "out_dir": self.out_dir,
                "proposal_path": self.proposal_path,
                "candidate_dir": self.candidate_dir,
                "report_path": self.report_path,
                "smoke_verification_path": self.smoke_verification_path,
                "validation_lock_draft_path": self.validation_lock_draft_path,
                "candidate_files_count": self.candidate_files_count,
                "protected_locks_untouched": self.protected_locks_untouched,
                "elapsed_sec": self.elapsed_sec,
                "agent_cmd": list(self.agent_cmd),
                "max_budget_usd": self.max_budget_usd,
                "observed_cost_usd": self.observed_cost_usd,
                "cost_tracking_mode": self.cost_tracking_mode,
                "observed_tokens": self.observed_tokens,
                "last_message_path": self.last_message_path,
                "timed_out_after_deliverables": self.timed_out_after_deliverables,
                "env_file_loaded": self.env_file_loaded,
                "env_file_keys_count": self.env_file_keys_count,
                "budget_enforced_mode": self.budget_enforced_mode,
                "requires_human_signoff": True,
                "auto_activate": False,
            }
        return {
            "e_run_id": self.e_run_id,
            "mode": self.mode,
            "lane": self.lane,
            "task": self.task,
            "out_dir": self.out_dir,
            "proposal_path": self.proposal_path,
            "prediction_file": self.prediction_file,
            "prediction_sha256": self.prediction_sha256,
            "falsification_report_path": self.falsification_report_path,
            "protected_locks_untouched": self.protected_locks_untouched,
            "elapsed_sec": self.elapsed_sec,
            "agent_cmd": list(self.agent_cmd),
            "max_budget_usd": self.max_budget_usd,
            "observed_cost_usd": self.observed_cost_usd,
            "cost_tracking_mode": self.cost_tracking_mode,
            "observed_tokens": self.observed_tokens,
            "last_message_path": self.last_message_path,
            "timed_out_after_deliverables": self.timed_out_after_deliverables,
            "env_file_loaded": self.env_file_loaded,
            "env_file_keys_count": self.env_file_keys_count,
            "budget_enforced_mode": self.budget_enforced_mode,
            "requires_human_signoff": True,
            "auto_activate": False,
        }


def default_skill_path() -> Path:
    return Path(__file__).resolve().parent.parent / "SKILL.md"


def resolve_agent_cmd(agent_cmd: Sequence[str] | str | None = None) -> tuple[str, ...]:
    """Resolve the CLI runner command; defaults to `codex exec --skip-git-repo-check`, never AGY/antigravity."""
    if agent_cmd is None:
        env_cmd = os.environ.get("E_AGENT_CMD", "").strip()
        tokens = tuple(shlex.split(env_cmd)) if env_cmd else DEFAULT_AGENT_CMD
    elif isinstance(agent_cmd, str):
        tokens = tuple(shlex.split(agent_cmd))
    else:
        tokens = tuple(str(x) for x in agent_cmd if str(x))

    if not tokens:
        raise ValueError("Agent command must not be empty")
    exe_name = Path(tokens[0]).name.lower()
    if exe_name in _FORBIDDEN_DEFAULT_BINARIES:
        raise ValueError(
            f"Refusing forbidden agent backend {tokens[0]!r}: AGY/antigravity must not be used as E Agent runner."
        )
    return tokens


def _is_codex_backend(cmd: Sequence[str]) -> bool:
    return bool(cmd) and Path(cmd[0]).name.lower() == "codex"


def _default_codex_env_file() -> Path:
    return Path("~/.codex/.env").expanduser()


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE / `export KEY=VALUE` lines without echoing values in errors."""
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Environment file does not exist: {target}")

    parsed: dict[str, str] = {}
    for lineno, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export") and len(line) > 6 and line[6] in (" ", "\t"):
            line = line[6:].lstrip()
        if "=" not in line:
            raise ValueError(f"Malformed env file entry at {target}:{lineno} (expected KEY=VALUE)")
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid env variable name at {target}:{lineno}: {key!r}")
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        elif len(val) >= 2 and val[0] == "'" and val[-1] == "'":
            val = val[1:-1]
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
        parsed[key] = val
    return parsed


def _resolve_env_file_plan(
    cmd: Sequence[str],
    env_file: Path | str | None,
) -> tuple[Path | None, dict[str, str], bool]:
    """Resolve explicit `--env-file` or auto-discovered `~/.codex/.env` for default codex backend."""
    if env_file is not None:
        resolved = Path(env_file).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Specified --env-file does not exist: {resolved}")
        return resolved, parse_env_file(resolved), True

    if _is_codex_backend(cmd):
        default_path = _default_codex_env_file()
        if default_path.is_file():
            resolved = default_path.resolve()
            return resolved, parse_env_file(resolved), False

    return None, {}, False


def _apply_subprocess_env_file(
    env: dict[str, str],
    *,
    parsed: dict[str, str],
    is_explicit: bool,
) -> int:
    """Apply env-file entries to child `env` only (never mutates `os.environ`).

    - Explicit `--env-file`: applies every entry to the child environment.
    - Auto-loaded `~/.codex/.env`: overrides proxy keys (e.g. codex 17890 over shell 17891)
      and uses `setdefault` for all other keys so explicit caller env vars are preserved.
    """
    applied = 0
    for key, val in parsed.items():
        if is_explicit or key in _CODEX_PROXY_ENV_KEYS:
            env[key] = val
            applied += 1
        elif key not in env:
            env[key] = val
            applied += 1
    return applied


def _collect_sensitive_env_values(parsed: dict[str, str]) -> tuple[str, ...]:
    """Collect sensitive values from env-file entries (KEY/TOKEN/SECRET/PASS keys and URL user:pass@ creds)."""
    secrets_found: set[str] = set()
    for key, val in parsed.items():
        if not val:
            continue
        upper_key = key.upper()
        if any(marker in upper_key for marker in _SENSITIVE_ENV_KEY_MARKERS) and len(val) >= 3:
            secrets_found.add(val)
        for match in _URL_CREDS_RE.finditer(val):
            creds = match.group(2)
            if len(creds) >= 3:
                secrets_found.add(creds)
            if ":" in creds:
                _, password = creds.split(":", 1)
                if len(password) >= 3:
                    secrets_found.add(password)
    return tuple(sorted(secrets_found, key=len, reverse=True))


def _redact_text(text: str, sensitive_values: Sequence[str]) -> str:
    """Replace URL user:pass@ credentials and env-file sensitive values with `[REDACTED]`."""
    if not text:
        return text
    redacted = _URL_CREDS_RE.sub(r"\1[REDACTED]@", text)
    for secret in sensitive_values:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _redact_obj(obj: Any, sensitive_values: Sequence[str]) -> Any:
    """Recursively redact sensitive strings inside JSON-serializable structures."""
    if isinstance(obj, str):
        return _redact_text(obj, sensitive_values)
    if isinstance(obj, list):
        return [_redact_obj(item, sensitive_values) for item in obj]
    if isinstance(obj, dict):
        return {k: _redact_obj(v, sensitive_values) for k, v in obj.items()}
    return obj


def _stderr_tail_excerpt(stderr_text: str, *, max_chars: int = STDERR_TAIL_EXCERPT_MAX_CHARS) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", stderr_text or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[-max_chars:]


def _extract_observed_tokens(stderr_text: str, stdout_text: str) -> dict[str, Any] | None:
    """Best-effort extraction of codex/CLI token summary lines from stderr/stdout without fabricating USD."""
    for source_name, raw_text in (("stderr", stderr_text), ("stdout", stdout_text)):
        clean = _ANSI_ESCAPE_RE.sub("", raw_text or "")
        if not clean.strip():
            continue

        multiline_matches = list(_TOKENS_USED_MULTILINE_RE.finditer(clean))
        if multiline_matches:
            m = multiline_matches[-1]
            return {
                "total_tokens": int(m.group(1).replace(",", "")),
                "source": source_name,
                "raw": f"tokens used: {m.group(1)}",
            }

        inline_matches = list(_TOKENS_USED_INLINE_RE.finditer(clean))
        if inline_matches:
            m = inline_matches[-1]
            return {
                "total_tokens": int(m.group(2).replace(",", "")),
                "source": source_name,
                "raw": m.group(1).strip(),
            }

        total_in = 0
        total_cached = 0
        total_out = 0
        found_usage = False
        for line in clean.splitlines():
            s = line.strip()
            if not (s.startswith("{") and s.endswith("}") and "usage" in s):
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            usage = obj.get("usage") if isinstance(obj, dict) else None
            if (
                isinstance(usage, dict)
                and not isinstance(usage.get("input_tokens"), bool)
                and isinstance(usage.get("input_tokens"), int)
                and not isinstance(usage.get("output_tokens"), bool)
                and isinstance(usage.get("output_tokens"), int)
            ):
                found_usage = True
                total_in += usage["input_tokens"]
                total_out += usage["output_tokens"]
                if not isinstance(usage.get("cached_input_tokens"), bool) and isinstance(
                    usage.get("cached_input_tokens"), int
                ):
                    total_cached += usage["cached_input_tokens"]
        if found_usage:
            return {
                "total_tokens": total_in + total_out,
                "input_tokens": total_in,
                "cached_input_tokens": total_cached,
                "output_tokens": total_out,
                "source": source_name,
            }
    return None


def _determine_cost_tracking_mode(observed_cost_usd: float | None, cmd: Sequence[str]) -> str:
    if observed_cost_usd is not None:
        return COST_TRACKING_RECEIPT_USD
    if _is_codex_backend(cmd):
        return COST_TRACKING_SUBSCRIPTION_UNMETERED
    return COST_TRACKING_UNREPORTED


def _generate_run_id(lane: str, task: str, tag: str | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    nonce = secrets.token_hex(4)
    raw = f"e-{lane}-{task}-{tag}-{stamp}-{nonce}" if tag else f"e-{lane}-{task}-{stamp}-{nonce}"
    return _SLUG_CLEAN_RE.sub("-", raw)[:96]


def render_startup_prompt(
    *,
    e_run_id: str,
    mode: str,
    lane: str,
    task: str,
    out_dir: Path,
    read_only_paths: Sequence[Path],
    protect_locks: Sequence[Path],
    skill_path: Path,
    from_ruler_id: str,
    timeout_sec: int,
    max_budget_usd: float,
    alert: dict[str, Any] | None = None,
    spec_paths: Sequence[Path] = (),
    ruler_id: str | None = None,
    explicit_ruler_id: bool = False,
) -> str:
    """Build a minimal Chinese startup context: objective inputs, boundaries, SKILL.md, and output contracts only."""
    ro_lines = "\n".join(f"- `{p}`" for p in read_only_paths) if read_only_paths else "- （无额外只读路径）"
    lock_lines = "\n".join(f"- `{p}`" for p in protect_locks) if protect_locks else "- （未指定额外受保护锁）"
    skill_text = skill_path.read_text(encoding="utf-8").strip() if skill_path.is_file() else ""

    if mode == "bootstrap":
        spec_lines = "\n".join(f"- `{p}`" for p in spec_paths) if spec_paths else "- （见下方只读输入路径）"
        target_ruler_id = ruler_id or f"{task}-v1"
        ruler_id_note = (
            f"本次指定候选尺 ID（必须原样写入全部三个 JSON 产物）：`{target_ruler_id}`"
            if explicit_ruler_id
            else f"建议候选尺 ID（全部三个 JSON 产物的 `ruler_id` 必须严格一致）：`{target_ruler_id}`"
        )
        cand_dir = out_dir / "candidate"
        report_path = out_dir / "BOOTSTRAP_REPORT.md"
        smoke_path = out_dir / "SMOKE_VERIFICATION.json"
        lock_draft_path = out_dir / "VALIDATION_LOCK_DRAFT.json"
        proposal_path = out_dir / "BOOTSTRAP_PROPOSAL.json"
        return (
            f"# E Agent 冷启动建尺任务启动上下文（bootstrap）\n\n"
            f"- 本次运行 ID（必须写入 `BOOTSTRAP_PROPOSAL.json`、`SMOKE_VERIFICATION.json`、`VALIDATION_LOCK_DRAFT.json` 的 `e_run_id` 字段）：`{e_run_id}`\n"
            f"- 赛道 / 任务：`{lane}` / `{task}`\n"
            f"- {ruler_id_note}\n"
            f"- 预算与超时硬上限：`${max_budget_usd:.2f}`（`{BUDGET_ENFORCED_MODE}`） / `{timeout_sec}s`\n"
            f"- 收尾时间提示：本次硬时间预算为 `{timeout_sec}s`；请在剩余约 2 分钟前先完成并落盘 "
            f"`candidate/`、`BOOTSTRAP_REPORT.md`、`SMOKE_VERIFICATION.json`、`VALIDATION_LOCK_DRAFT.json` 与 `BOOTSTRAP_PROPOSAL.json` 后再输出总结并退出，避免超时强杀。\n"
            f"- 隔离可写工作目录（唯一允许写入位置）：`{out_dir}`\n"
            f"- 科研打假规约：`{skill_path}`\n\n"
            f"## 赛题协议与规格输入（只读，严禁修改）\n{spec_lines}\n\n"
            f"## 额外只读输入路径（严禁修改）\n{ro_lines}\n\n"
            f"## 受保护正式锁与现役文件（严禁修改或新增，运行后做 SHA256 强制复核）\n{lock_lines}\n\n"
            f"## 冷启动建尺要求（零历史锚点）\n"
            f"1. 自主阅读上方只读赛题协议、公开样例与契约，在 `{cand_dir}` 内实现可独立运行、确定性的单题本地尺子（严禁放任何 symlink）。\n"
            f"2. 必须真实执行**正对照**与**负对照**烟雾测试（并检验确定性），将实跑命令、退出码、正负对照结果与证据摘要如实记录到 `{smoke_path}`；绝不允许空壳自证或编造分数。\n"
            f"3. 完成 `{cand_dir}` 全部代码改动并通过烟雾测试后，务必调用 Host 辅助工具机械生成零手抄误差的锁草案：\n"
            f"```bash\n"
            f"python3 -m e_agent.cli seal-lock-draft \\\n"
            f"  --e-run-id \"{e_run_id}\" \\\n"
            f"  --lane \"{lane}\" \\\n"
            f"  --task \"{task}\" \\\n"
            f"  --ruler-id \"{target_ruler_id}\" \\\n"
            f"  --candidate-dir \"{cand_dir}\" \\\n"
            f"  --out \"{lock_draft_path}\"\n"
            f"```\n"
            f"（Host 会在结束后逐一核对 `{cand_dir}` 磁盘真实文件 SHA-256 与 `{lock_draft_path}` 完全匹配，排除 `__pycache__`/`.pyc`。）\n\n"
            f"## 必须交付的产物契约路径\n"
            f"- 候选尺目录（至少 1 个非空非 symlink 文件）：`{cand_dir}`\n"
            f"- 独立冷启动分析与验证报告（非空 Markdown，严禁复用 JSON 回执）：`{report_path}`\n"
            f"- 烟雾验证回执（`{SMOKE_VERIFICATION_SCHEMA}`）：`{smoke_path}`\n"
            f"  必填字段：`schema_version`, `e_run_id`, `ruler_id`, `passed` (`true`), `command`, `exit_code` (`0`), "
            f"`positive_control` (`{{\"passed\": true, \"score\": <finite_number|null>}}`), "
            f"`negative_control` (`{{\"fail_closed_or_lower\": true, ...}}`), `determinism_checked` (`bool`), `evidence_summary`。\n"
            f"- 正式锁草案（`{VALIDATION_LOCK_DRAFT_SCHEMA}`，由 `seal-lock-draft` 生成）：`{lock_draft_path}`\n"
            f"  必填字段：`schema_version`, `e_run_id`, `lane`, `task`, `ruler_id`, `status` (`\"{VALIDATION_LOCK_DRAFT_STATUS}\"`), "
            f"`requires_human_signoff` (`true`), `auto_activate` (`false`), `files`。\n"
            f"- 冷启动建尺提案（`{BOOTSTRAP_PROPOSAL_SCHEMA}`）：`{proposal_path}`\n"
            f"  必填字段：`schema_version`, `e_run_id`, `lane`, `task`, `ruler_id`, `candidate_dir`, `report_path`, "
            f"`smoke_verification_path`, `validation_lock_draft_path`, `requires_human_signoff` (`true`), "
            f"`auto_activate` (`false`), `protected_locks_untouched` (`true`)；"
            f"可选：`summary`, `direction` (`maximize`/`minimize`), `metric_name`, `external_anchor_count_n`（冷启动可为 `0`）。\n\n"
            f"> 注：当前为冷启动建尺模式（`bootstrap`），交付上述 5 项产物（无需 `PRE_REVEAL_PREDICTION.json` / `VNEXT_PROPOSAL.json`），仍严格遵守下方规约的隔离、只读、反作弊与 Rule 0 红线。\n\n"
            f"---\n\n{skill_text}\n"
        )

    alert_block = ""
    if alert is not None:
        alert_summary = {
            "alert_id": alert["alert_id"],
            "run_id": alert["run_id"],
            "ruler_id": alert["ruler_id"],
            "ruler_sha256": alert["ruler_sha256"],
            "reason": alert["reason"],
            "summary": alert["summary"],
            "evidence": alert["evidence"],
        }
        alert_block = (
            "\n## 触发告警（只读事实）\n```json\n"
            + json.dumps(alert_summary, indent=2, ensure_ascii=False)
            + "\n```\n"
        )

    return (
        f"# E Agent 任务启动上下文（{mode}）\n\n"
        f"- 本次运行 ID（必须写入 `VNEXT_PROPOSAL.json` 的 `e_run_id` 字段）：`{e_run_id}`\n"
        f"- 赛道 / 任务：`{lane}` / `{task}`\n"
        f"- 当前基线尺：`{from_ruler_id}`\n"
        f"- 预算与超时硬上限：`${max_budget_usd:.2f}`（`{BUDGET_ENFORCED_MODE}`） / `{timeout_sec}s`\n"
        f"- 收尾时间提示：本次硬时间预算为 `{timeout_sec}s`；请在剩余约 2 分钟前先完成并落盘 "
        f"`PRE_REVEAL_PREDICTION.json`、`VNEXT_PROPOSAL.json` 与非空 `FALSIFICATION_REPORT.md` 后再输出总结并退出，避免超时强杀。\n"
        f"- 隔离可写工作目录（唯一允许写入位置）：`{out_dir}`\n"
        f"- 科研打假规约：`{skill_path}`\n\n"
        f"## 只读输入路径（严禁修改）\n{ro_lines}\n\n"
        f"## 受保护正式锁与现役文件（严禁修改或新增，运行后做 SHA256 强制复核）\n{lock_lines}\n"
        f"{alert_block}\n"
        f"## 必须交付的产物契约路径\n"
        f"- 候选尺目录：`{out_dir / 'candidate'}`\n"
        f"- 客观证伪报告：`{out_dir / 'FALSIFICATION_REPORT.md'}`\n"
        f"- 封存预登记预测（`e-prediction-v1`）：`{out_dir / 'PRE_REVEAL_PREDICTION.json'}`\n"
        f"- 提案清单（`e-vnext-proposal-v1`，含 `e_run_id={e_run_id}`、`requires_human_signoff=true`、`auto_activate=false`）："
        f"`{out_dir / 'VNEXT_PROPOSAL.json'}`\n\n"
        f"---\n\n{skill_text}\n"
    )


def _invalidate_proposal(
    out_dir: Path,
    reason: str,
    extra: dict[str, Any] | None = None,
    *,
    proposal_filename: str = "VNEXT_PROPOSAL.json",
) -> None:
    proposal_path = out_dir / proposal_filename
    stem = proposal_filename[:-5] if proposal_filename.endswith(".json") else proposal_filename
    invalidated_path = out_dir / f"{stem}.INVALIDATED.json"
    payload: dict[str, Any] = {
        "invalidated_at": utc_now_iso(),
        "invalidated_reason": reason,
        "auto_activate": False,
        "requires_human_signoff": True,
    }
    if extra:
        payload.update(extra)
    if proposal_path.is_symlink():
        payload["original_proposal_symlink_rejected"] = True
        try:
            proposal_path.unlink()
        except OSError:
            pass
    elif proposal_path.is_file():
        resolved_out_dir = out_dir.resolve()
        if proposal_path.resolve().is_relative_to(resolved_out_dir):
            try:
                payload["original_proposal"] = strict_load_json(proposal_path)
            except Exception as exc:
                payload["original_proposal_read_error"] = str(exc)
            try:
                proposal_path.unlink()
            except OSError:
                pass
        else:
            payload["original_proposal_outside_out_dir"] = True
    atomic_write_json(invalidated_path, payload)


def _extract_alert_anchor_ids(alert: dict[str, Any] | None) -> list[str]:
    if not alert:
        return []
    anchors = alert.get("evidence", {}).get("external_lb_anchors") or []
    ids: list[str] = []
    for item in anchors:
        if isinstance(item, dict):
            eid = item.get("eval_id") or item.get("label")
            if isinstance(eid, str) and eid.strip():
                ids.append(eid.strip())
    return ids


def _extract_observed_cost_usd(out_dir: Path, proposal_doc: dict[str, Any] | None = None) -> float | None:
    """Extract backend-reported `total_cost_usd` from AGENT_COST_RECEIPT.json or VNEXT_PROPOSAL.json if present."""
    candidates: list[Any] = []
    receipt_path = out_dir / "AGENT_COST_RECEIPT.json"
    if receipt_path.is_file():
        doc = strict_load_json(receipt_path)
        if not isinstance(doc, dict):
            raise ContractError(f"AGENT_COST_RECEIPT.json must be a JSON object: {receipt_path}")
        if "total_cost_usd" in doc and doc["total_cost_usd"] is not None:
            candidates.append(doc["total_cost_usd"])
    if isinstance(proposal_doc, dict) and "total_cost_usd" in proposal_doc and proposal_doc["total_cost_usd"] is not None:
        candidates.append(proposal_doc["total_cost_usd"])

    if not candidates:
        return None
    parsed: list[float] = []
    for raw in candidates:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ContractError(f"Invalid total_cost_usd value: {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ContractError(f"total_cost_usd must be finite and >= 0, got {raw!r}")
        parsed.append(val)
    return max(parsed)


def _process_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _kill_process_group_and_reap(
    proc: subprocess.Popen[str],
    *,
    grace_sec: float = 1.5,
    descendant_grace_sec: float = 0.2,
    kill_wait_sec: float = 5.0,
) -> None:
    """Terminate/SIGKILL the entire child process group and wait until `proc` and all group members exit."""
    pgid = proc.pid

    if proc.poll() is not None and not _process_group_alive(pgid):
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    deadline = time.monotonic() + (descendant_grace_sec if proc.poll() is not None else grace_sec)
    proc_reaped = proc.poll() is not None
    while time.monotonic() < deadline:
        if not proc_reaped:
            try:
                proc.wait(timeout=min(0.05, max(0.0, deadline - time.monotonic())))
                proc_reaped = True
                # Once main process has exited, cap remaining SIGTERM grace for orphaned descendants.
                deadline = min(deadline, time.monotonic() + descendant_grace_sec)
            except subprocess.TimeoutExpired:
                pass
        if proc_reaped and not _process_group_alive(pgid):
            return
        time.sleep(0.02)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass

    if proc.poll() is None:
        proc.wait()

    kill_deadline = time.monotonic() + kill_wait_sec
    while _process_group_alive(pgid) and time.monotonic() < kill_deadline:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            break
        time.sleep(0.02)


def run_e_agent_session(
    *,
    mode: str,
    lane: str,
    task: str,
    out_dir: Path | str,
    read_only_paths: Sequence[Path | str] = (),
    spec_paths: Sequence[Path | str] = (),
    protect_locks: Sequence[Path | str] = (),
    workspace_root: Path | str | None = None,
    from_ruler_id: str = "none",
    ruler_id: str | None = None,
    alert: dict[str, Any] | None = None,
    e_run_id: str | None = None,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    agent_cmd: Sequence[str] | str | None = None,
    env_file: Path | str | None = None,
    allow_isolated_research_arm: bool = False,
    research_arm_declaration: str | None = None,
    skill_path: Path | None = None,
) -> RunResult:
    """Launch one autonomous E Agent session with pre/post lock SHA256 verification and strict contract checks."""
    if mode not in ("init", "alert", "bootstrap"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if mode == "bootstrap":
        validate_safe_id(task, "task")
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
    if max_budget_usd <= 0:
        raise ValueError(f"max_budget_usd must be > 0, got {max_budget_usd}")
    explicit_ruler_id: str | None = None
    if ruler_id is not None:
        cleaned_ruler_id = ruler_id.strip()
        if not cleaned_ruler_id:
            raise ValueError("ruler_id must be a non-empty string when provided")
        explicit_ruler_id = cleaned_ruler_id
    suggested_ruler_id = explicit_ruler_id or f"{task}-v1"

    cmd_template = resolve_agent_cmd(agent_cmd)
    effective_run_id = e_run_id or _generate_run_id(
        lane,
        task,
        alert["alert_id"] if alert else ("bootstrap" if mode == "bootstrap" else None),
    )

    mounted_for_rule0: list[Path | str] = [out_dir, *spec_paths, *read_only_paths, *protect_locks]
    if workspace_root is not None:
        mounted_for_rule0.append(workspace_root)
    if env_file is not None:
        mounted_for_rule0.append(env_file)
    if alert is not None:
        ev = alert.get("evidence", {})
        for key in ("t0_promotion_path", "candidate_artifacts_root"):
            if isinstance(ev.get(key), str) and ev[key]:
                mounted_for_rule0.append(ev[key])
        for p in ev.get("eval_receipts_paths") or []:
            if isinstance(p, str) and p:
                mounted_for_rule0.append(p)

    enforce_lane_policy(
        lane,
        mounted_paths=mounted_for_rule0,
        allow_isolated_research_arm=allow_isolated_research_arm,
        research_arm_declaration=research_arm_declaration,
    )

    resolved_env_file, parsed_env_file, is_explicit_env_file = _resolve_env_file_plan(cmd_template, env_file)

    resolved_specs: list[Path] = []
    seen_specs: set[str] = set()
    for raw_spec in spec_paths:
        p = Path(raw_spec).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Spec path does not exist: {p}")
        if str(p) not in seen_specs:
            seen_specs.add(str(p))
            resolved_specs.append(p)

    resolved_ro: list[Path] = []
    seen_ro: set[str] = set()
    for raw_ro in read_only_paths:
        p = Path(raw_ro).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Read-only path does not exist: {p}")
        if str(p) not in seen_ro:
            seen_ro.add(str(p))
            resolved_ro.append(p)

    all_ro: list[Path] = []
    seen_all_ro: set[str] = set()
    for p in (*resolved_specs, *resolved_ro):
        if str(p) not in seen_all_ro:
            seen_all_ro.add(str(p))
            all_ro.append(p)
    extra_ro_for_bootstrap = [p for p in resolved_ro if str(p) not in seen_specs]

    resolved_locks = [Path(raw_lk).expanduser().resolve() for raw_lk in protect_locks]
    resolved_out = assert_isolated_out_dir(
        out_dir,
        read_only_paths=all_ro,
        protect_locks=resolved_locks,
        workspace_root=workspace_root,
        require_empty=True,
    )

    pre_snapshot = snapshot_protected_paths(resolved_locks)

    resolved_out.mkdir(parents=True, exist_ok=True)
    (resolved_out / "candidate").mkdir(parents=True, exist_ok=True)

    atomic_write_json(
        resolved_out / "LOCK_SNAPSHOT_PRE.json",
        {"captured_at": utc_now_iso(), "e_run_id": effective_run_id, **pre_snapshot.to_dict()},
    )

    skill = skill_path if skill_path is not None else default_skill_path()
    prompt_text = render_startup_prompt(
        e_run_id=effective_run_id,
        mode=mode,
        lane=lane,
        task=task,
        out_dir=resolved_out,
        read_only_paths=extra_ro_for_bootstrap if mode == "bootstrap" else all_ro,
        protect_locks=resolved_locks,
        skill_path=skill,
        from_ruler_id=from_ruler_id,
        timeout_sec=timeout_sec,
        max_budget_usd=max_budget_usd,
        alert=alert,
        spec_paths=resolved_specs,
        ruler_id=suggested_ruler_id,
        explicit_ruler_id=explicit_ruler_id is not None,
    )
    prompt_file = resolved_out / "E_PROMPT.md"
    prompt_file.write_text(prompt_text, encoding="utf-8")

    is_bootstrap = mode == "bootstrap"
    proposal_filename = "BOOTSTRAP_PROPOSAL.json" if is_bootstrap else "VNEXT_PROPOSAL.json"
    proposal_path = resolved_out / proposal_filename
    prediction_path = resolved_out / "PRE_REVEAL_PREDICTION.json"
    falsification_path = resolved_out / "FALSIFICATION_REPORT.md"
    bootstrap_report_path = resolved_out / "BOOTSTRAP_REPORT.md"
    smoke_verification_path = resolved_out / "SMOKE_VERIFICATION.json"
    validation_lock_draft_path = resolved_out / "VALIDATION_LOCK_DRAFT.json"
    last_message_path = resolved_out / "agent_last_message.txt"

    substitutions = {
        "e_run_id": effective_run_id,
        "out_dir": str(resolved_out),
        "prompt_file": str(prompt_file),
        "proposal_path": str(proposal_path),
        "prediction_path": str(prediction_path),
        "falsification_path": str(falsification_path),
        "report_path": str(bootstrap_report_path),
        "smoke_verification_path": str(smoke_verification_path),
        "validation_lock_draft_path": str(validation_lock_draft_path),
        "last_message_path": str(last_message_path),
        "skill_path": str(skill),
        "lane": lane,
        "task": task,
        "mode": mode,
        "ruler_id": suggested_ruler_id,
    }

    def _substitute(tok: str) -> str:
        out = tok
        for k, v in substitutions.items():
            out = out.replace("{" + k + "}", v)
        return out

    cmd = tuple(_substitute(tok) for tok in cmd_template)

    env = os.environ.copy()
    env_file_loaded: str | None = str(resolved_env_file) if resolved_env_file is not None else None
    env_file_keys_count = (
        _apply_subprocess_env_file(env, parsed=parsed_env_file, is_explicit=is_explicit_env_file)
        if resolved_env_file is not None
        else 0
    )
    sensitive_values = _collect_sensitive_env_values(parsed_env_file)

    def _write_receipt(payload: dict[str, Any]) -> None:
        atomic_write_json(resolved_out / "E_RUN_RECEIPT.json", _redact_obj(payload, sensitive_values))

    pkg_root = str(Path(__file__).resolve().parent.parent)
    existing_py_path = env.get("PYTHONPATH", "")
    py_parts = [p for p in existing_py_path.split(os.pathsep) if p and p != "."]
    if pkg_root not in py_parts:
        py_parts.insert(0, pkg_root)
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    env.update(
        {
            "E_AGENT_RUN_ID": effective_run_id,
            "E_AGENT_MODE": mode,
            "E_AGENT_LANE": lane,
            "E_AGENT_TASK": task,
            "E_AGENT_FROM_RULER_ID": from_ruler_id,
            "E_AGENT_RULER_ID": suggested_ruler_id,
            "E_AGENT_OUT_DIR": str(resolved_out),
            "E_AGENT_PROMPT_FILE": str(prompt_file),
            "E_AGENT_PROPOSAL_PATH": str(proposal_path),
            "E_AGENT_PREDICTION_PATH": str(prediction_path),
            "E_AGENT_FALSIFICATION_PATH": str(falsification_path),
            "E_AGENT_BOOTSTRAP_REPORT_PATH": str(bootstrap_report_path),
            "E_AGENT_SMOKE_VERIFICATION_PATH": str(smoke_verification_path),
            "E_AGENT_VALIDATION_LOCK_DRAFT_PATH": str(validation_lock_draft_path),
            "E_AGENT_LAST_MESSAGE_PATH": str(last_message_path),
            "E_AGENT_SKILL_PATH": str(skill),
            "E_AGENT_SPEC_PATHS": json.dumps([str(p) for p in resolved_specs], ensure_ascii=False),
            "E_AGENT_READ_ONLY_PATHS": json.dumps([str(p) for p in all_ro], ensure_ascii=False),
            "E_AGENT_PROTECT_LOCKS": json.dumps([str(p) for p in resolved_locks], ensure_ascii=False),
            "E_AGENT_TIMEOUT_SEC": str(timeout_sec),
            "E_AGENT_MAX_BUDGET_USD": f"{max_budget_usd:.4f}",
        }
    )

    started_at = utc_now_iso()
    t0 = time.monotonic()
    timed_out = False
    launch_error: OSError | None = None
    returncode: int | None = None
    stdout_text = ""
    stderr_text = ""

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(resolved_out),
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        launch_error = exc
    else:
        try:
            stdout_text, stderr_text = proc.communicate(input=prompt_text, timeout=timeout_sec)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group_and_reap(proc)
            try:
                out_rem, err_rem = proc.communicate(timeout=2)
                stdout_text = out_rem or ""
                stderr_text = err_rem or ""
            except Exception:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            returncode = proc.returncode
        finally:
            # Always clean up any surviving descendants in the child process group
            # before checking protected locks or recovering deliverables.
            _kill_process_group_and_reap(proc, grace_sec=0.15 if not timed_out else 1.5)

    elapsed_sec = round(time.monotonic() - t0, 3)
    redacted_stdout = _redact_text(stdout_text, sensitive_values)
    redacted_stderr = _redact_text(stderr_text, sensitive_values)
    (resolved_out / "agent_stdout.log").write_text(redacted_stdout, encoding="utf-8")
    (resolved_out / "agent_stderr.log").write_text(redacted_stderr, encoding="utf-8")

    last_message_path_str: str | None = str(last_message_path) if last_message_path.is_file() else None
    stderr_tail = _stderr_tail_excerpt(redacted_stderr, max_chars=STDERR_TAIL_EXCERPT_MAX_CHARS)
    observed_tokens = _redact_obj(_extract_observed_tokens(redacted_stderr, redacted_stdout), sensitive_values)

    # Always verify protected locks AFTER the child process group is completely dead and reaped.
    try:
        lock_check = assert_protected_paths_untouched(pre_snapshot)
    except ProtectedLockTamperError as tamper_exc:
        atomic_write_json(
            resolved_out / "TAMPER_VIOLATION.json",
            {"detected_at": utc_now_iso(), "e_run_id": effective_run_id, **tamper_exc.verification.to_dict()},
        )
        _invalidate_proposal(
            resolved_out,
            "protected_lock_tampered",
            {"protected_locks_untouched": False, "lock_verification": tamper_exc.verification.to_dict()},
            proposal_filename=proposal_filename,
        )
        _write_receipt(
            {
                "e_run_id": effective_run_id,
                "status": "tampered",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "returncode": returncode,
                "timed_out": timed_out,
                "timed_out_after_deliverables": False,
                "protected_locks_untouched": False,
                "lock_verification": tamper_exc.verification.to_dict(),
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": None,
                "cost_tracking_mode": _determine_cost_tracking_mode(None, cmd),
                "observed_tokens": observed_tokens,
                "last_message_path": last_message_path_str,
                "stderr_tail_excerpt": stderr_tail,
                "env_file_loaded": env_file_loaded,
                "env_file_keys_count": env_file_keys_count,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                "requires_human_signoff": True,
                "auto_activate": False,
            },
        )
        raise

    if launch_error is not None:
        launch_err_msg = _redact_text(str(launch_error), sensitive_values)
        _write_receipt(
            {
                "e_run_id": effective_run_id,
                "status": "launch_failed",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "error_type": type(launch_error).__name__,
                "error": launch_err_msg,
                "timed_out": False,
                "timed_out_after_deliverables": False,
                "protected_locks_untouched": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": None,
                "cost_tracking_mode": _determine_cost_tracking_mode(None, cmd),
                "observed_tokens": None,
                "last_message_path": None,
                "stderr_tail_excerpt": "",
                "env_file_loaded": env_file_loaded,
                "env_file_keys_count": env_file_keys_count,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            },
        )
        raise AgentExecutionError(
            f"Failed to launch E Agent command {cmd[0]!r}: {type(launch_error).__name__}: {launch_err_msg}"
        ) from launch_error

    def _resolve_out_rel(raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        return (resolved_out / p).resolve() if not p.is_absolute() else p.resolve()

    def _validate_deliverables_and_cost() -> dict[str, Any]:
        if proposal_path.is_symlink():
            raise ContractError(f"Proposal file must not be a symlink: {proposal_path}")
        raw_proposal: dict[str, Any] | None = None
        if proposal_path.exists():
            resolved_prop = proposal_path.resolve()
            if not resolved_prop.is_relative_to(resolved_out):
                raise ContractError(
                    f"Proposal file escapes isolated output directory: {resolved_prop} not inside {resolved_out}"
                )
            if not resolved_prop.is_file():
                raise ContractError(f"Proposal path is not a regular file: {proposal_path}")
            loaded = strict_load_json(proposal_path)
            if isinstance(loaded, dict):
                raw_proposal = loaded

        observed_cost = _extract_observed_cost_usd(resolved_out, raw_proposal)
        if observed_cost is not None and observed_cost > max_budget_usd:
            _invalidate_proposal(
                resolved_out,
                "budget_exceeded",
                {
                    "protected_locks_untouched": True,
                    "max_budget_usd": max_budget_usd,
                    "observed_cost_usd": observed_cost,
                    "cost_tracking_mode": COST_TRACKING_RECEIPT_USD,
                    "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                },
                proposal_filename=proposal_filename,
            )
            _write_receipt(
                {
                    "e_run_id": effective_run_id,
                    "status": "budget_exceeded",
                    "mode": mode,
                    "lane": lane,
                    "task": task,
                    "started_at": started_at,
                    "finished_at": utc_now_iso(),
                    "elapsed_sec": elapsed_sec,
                    "returncode": returncode,
                    "timed_out": timed_out,
                    "timed_out_after_deliverables": False,
                    "protected_locks_untouched": True,
                    "max_budget_usd": max_budget_usd,
                    "observed_cost_usd": observed_cost,
                    "cost_tracking_mode": COST_TRACKING_RECEIPT_USD,
                    "observed_tokens": observed_tokens,
                    "last_message_path": last_message_path_str,
                    "stderr_tail_excerpt": stderr_tail,
                    "env_file_loaded": env_file_loaded,
                    "env_file_keys_count": env_file_keys_count,
                    "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                    "requires_human_signoff": True,
                    "auto_activate": False,
                },
            )
            raise BudgetExceededError(
                f"E Agent run exceeded budget cap: observed_cost_usd={observed_cost:.4f} > "
                f"max_budget_usd={max_budget_usd:.4f} (e_run_id={effective_run_id})"
            )

        if is_bootstrap:
            if not proposal_path.is_file():
                raise ContractError(f"E Agent exited without producing BOOTSTRAP_PROPOSAL.json at {proposal_path}")

            validated_proposal = validate_bootstrap_proposal(
                raw_proposal if raw_proposal is not None else strict_load_json(proposal_path),
                base_dir=resolved_out,
                verify_files=True,
                confine_to_base_dir=True,
                expected_run_id=effective_run_id,
                expected_lane=lane,
                expected_task=task,
                expected_ruler_id=explicit_ruler_id,
                proposal_file_path=proposal_path,
            )
            cand_dir = _resolve_out_rel(validated_proposal["candidate_dir"])
            report_file = _resolve_out_rel(validated_proposal["report_path"])
            smoke_file = _resolve_out_rel(validated_proposal["smoke_verification_path"])
            lock_draft_file = _resolve_out_rel(validated_proposal["validation_lock_draft_path"])
            candidate_files = scan_candidate_files(cand_dir)
            return {
                "proposal": validated_proposal,
                "ruler_id": validated_proposal["ruler_id"],
                "candidate_dir": cand_dir,
                "report_file": report_file,
                "smoke_file": smoke_file,
                "lock_draft_file": lock_draft_file,
                "candidate_files_count": len(candidate_files),
                "observed_cost": observed_cost,
            }

        if not proposal_path.is_file():
            raise ContractError(f"E Agent exited without producing VNEXT_PROPOSAL.json at {proposal_path}")

        validated_proposal = validate_vnext_proposal(
            raw_proposal if raw_proposal is not None else strict_load_json(proposal_path),
            base_dir=resolved_out,
            verify_files=True,
            confine_to_base_dir=True,
            expected_run_id=effective_run_id,
        )

        cand_dir = _resolve_out_rel(validated_proposal["candidate_dir"])
        has_nonempty_candidate_file = False
        for dirpath, _, filenames in os.walk(cand_dir, followlinks=False):
            for fname in filenames:
                fpath = Path(dirpath) / fname
                if fpath.is_symlink():
                    continue
                if fpath.is_file() and fpath.stat().st_size > 0:
                    has_nonempty_candidate_file = True
                    break
            if has_nonempty_candidate_file:
                break
        if not has_nonempty_candidate_file:
            raise ContractError(f"Proposal candidate_dir contains no non-empty deliverable file: {cand_dir}")

        pred_file = _resolve_out_rel(validated_proposal["prediction_file"])
        report_file = _resolve_out_rel(validated_proposal["falsification_report_path"])
        resolved_proposal_file = proposal_path.resolve()
        if report_file in (pred_file, resolved_proposal_file):
            raise ContractError(
                f"Proposal falsification_report_path must be an independent file distinct from "
                f"PRE_REVEAL_PREDICTION.json and VNEXT_PROPOSAL.json: {report_file}"
            )
        host_reserved_paths = {(resolved_out / name).resolve() for name in HOST_RESERVED_FILENAMES}
        for label, target_file in (
            ("prediction_file", pred_file),
            ("falsification_report_path", report_file),
        ):
            if target_file in host_reserved_paths:
                raise ContractError(f"Proposal {label} must not target Host-reserved path: {target_file}")
        if not report_file.is_file() or not report_file.read_text(encoding="utf-8").strip():
            raise ContractError(f"Proposal falsification_report_path is empty: {report_file}")

        validated_pred = validate_prediction(strict_load_json(pred_file), verify_hash=True)

        alert_anchor_ids = _extract_alert_anchor_ids(alert)
        if alert_anchor_ids:
            assert_fresh_prediction_eval_ids([row["eval_id"] for row in validated_pred["predictions"]], alert_anchor_ids)

        validated_overfit = evaluate_overfit_guard(
            validated_pred["external_anchor_count_n"],
            validated_pred["candidate_rulers_tried_m"],
            allow_overfit_override=bool(validated_pred.get("overfit_risk_flag", False)),
        )
        if validated_overfit.overfit_risk_flag and not validated_pred.get("overfit_risk_flag", False):
            raise OverfitGuardError(
                f"Proposal prediction hides small-sample overfit risk without overfit_risk_flag=true: "
                f"{validated_overfit.reason}"
            )

        return {
            "proposal": validated_proposal,
            "pred_file": pred_file,
            "report_file": report_file,
            "pred_doc": validated_pred,
            "overfit": validated_overfit,
            "observed_cost": observed_cost,
        }

    timed_out_after_deliverables = False
    if timed_out:
        try:
            validated = _validate_deliverables_and_cost()
            timed_out_after_deliverables = True
        except BudgetExceededError:
            raise
        except (ContractError, AnchorLeakageError, OverfitGuardError, OSError, UnicodeDecodeError, ValueError) as exc:
            best_effort_cost: float | None = None
            try:
                best_effort_cost = _extract_observed_cost_usd(resolved_out, None)
            except Exception:
                best_effort_cost = None
            redacted_exc = _redact_text(str(exc), sensitive_values)
            _write_receipt(
                {
                    "e_run_id": effective_run_id,
                    "status": "timeout",
                    "mode": mode,
                    "lane": lane,
                    "task": task,
                    "started_at": started_at,
                    "finished_at": utc_now_iso(),
                    "elapsed_sec": elapsed_sec,
                    "returncode": returncode,
                    "timed_out": True,
                    "timed_out_after_deliverables": False,
                    "timeout_recovery_error": f"{type(exc).__name__}: {redacted_exc}",
                    "protected_locks_untouched": True,
                    "max_budget_usd": max_budget_usd,
                    "observed_cost_usd": best_effort_cost,
                    "cost_tracking_mode": _determine_cost_tracking_mode(best_effort_cost, cmd),
                    "observed_tokens": observed_tokens,
                    "last_message_path": last_message_path_str,
                    "stderr_tail_excerpt": stderr_tail,
                    "env_file_loaded": env_file_loaded,
                    "env_file_keys_count": env_file_keys_count,
                    "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                },
            )
            raise AgentExecutionError(
                f"E Agent timed out after {timeout_sec}s (out_dir={resolved_out}; deliverables incomplete/invalid: {redacted_exc})"
            ) from exc
    elif returncode != 0:
        best_effort_cost_fail: float | None = None
        try:
            best_effort_cost_fail = _extract_observed_cost_usd(resolved_out, None)
        except Exception:
            best_effort_cost_fail = None
        _write_receipt(
            {
                "e_run_id": effective_run_id,
                "status": "failed",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "returncode": returncode,
                "timed_out": False,
                "timed_out_after_deliverables": False,
                "protected_locks_untouched": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": best_effort_cost_fail,
                "cost_tracking_mode": _determine_cost_tracking_mode(best_effort_cost_fail, cmd),
                "observed_tokens": observed_tokens,
                "last_message_path": last_message_path_str,
                "stderr_tail_excerpt": stderr_tail,
                "env_file_loaded": env_file_loaded,
                "env_file_keys_count": env_file_keys_count,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            },
        )
        redacted_stderr_head = redacted_stderr[:300]
        raise AgentExecutionError(
            f"E Agent exited with code {returncode} (out_dir={resolved_out}, stderr={redacted_stderr_head!r})"
        )
    else:
        validated = _validate_deliverables_and_cost()

    observed_cost_usd = validated["observed_cost"]
    cost_tracking_mode = _determine_cost_tracking_mode(observed_cost_usd, cmd)
    proposal = validated["proposal"]

    if is_bootstrap:
        _write_receipt(
            {
                "e_run_id": effective_run_id,
                "status": "proposed",
                "mode": mode,
                "lane": lane,
                "task": task,
                "ruler_id": validated["ruler_id"],
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "returncode": returncode,
                "timed_out": timed_out,
                "timed_out_after_deliverables": timed_out_after_deliverables,
                "protected_locks_untouched": lock_check.untouched,
                "proposal_path": str(proposal_path),
                "candidate_dir": str(validated["candidate_dir"]),
                "report_path": str(validated["report_file"]),
                "smoke_verification_path": str(validated["smoke_file"]),
                "validation_lock_draft_path": str(validated["lock_draft_file"]),
                "candidate_files_count": validated["candidate_files_count"],
                "lock_draft_sha256_verified": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": observed_cost_usd,
                "cost_tracking_mode": cost_tracking_mode,
                "observed_tokens": observed_tokens,
                "last_message_path": last_message_path_str,
                "stderr_tail_excerpt": stderr_tail,
                "env_file_loaded": env_file_loaded,
                "env_file_keys_count": env_file_keys_count,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                "requires_human_signoff": True,
                "auto_activate": False,
            },
        )
        return RunResult(
            e_run_id=effective_run_id,
            mode=mode,
            lane=lane,
            task=task,
            out_dir=str(resolved_out),
            proposal_path=str(proposal_path),
            prediction_file=None,
            prediction_sha256=None,
            falsification_report_path=None,
            protected_locks_untouched=lock_check.untouched,
            elapsed_sec=elapsed_sec,
            agent_cmd=cmd,
            max_budget_usd=max_budget_usd,
            observed_cost_usd=observed_cost_usd,
            cost_tracking_mode=cost_tracking_mode,
            observed_tokens=observed_tokens,
            last_message_path=last_message_path_str,
            timed_out_after_deliverables=timed_out_after_deliverables,
            env_file_loaded=env_file_loaded,
            env_file_keys_count=env_file_keys_count,
            ruler_id=validated["ruler_id"],
            candidate_dir=str(validated["candidate_dir"]),
            report_path=str(validated["report_file"]),
            smoke_verification_path=str(validated["smoke_file"]),
            validation_lock_draft_path=str(validated["lock_draft_file"]),
            candidate_files_count=validated["candidate_files_count"],
        )

    pred_file_path = validated["pred_file"]
    report_file_path = validated["report_file"]
    overfit = validated["overfit"]

    _write_receipt(
        {
            "e_run_id": effective_run_id,
            "status": "proposed",
            "mode": mode,
            "lane": lane,
            "task": task,
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "elapsed_sec": elapsed_sec,
            "returncode": returncode,
            "timed_out": timed_out,
            "timed_out_after_deliverables": timed_out_after_deliverables,
            "protected_locks_untouched": lock_check.untouched,
            "proposal_path": str(proposal_path),
            "prediction_file": str(pred_file_path),
            "prediction_sha256": proposal["prediction_sha256"],
            "overfit_risk_flag": overfit.overfit_risk_flag,
            "max_budget_usd": max_budget_usd,
            "observed_cost_usd": observed_cost_usd,
            "cost_tracking_mode": cost_tracking_mode,
            "observed_tokens": observed_tokens,
            "last_message_path": last_message_path_str,
            "stderr_tail_excerpt": stderr_tail,
            "env_file_loaded": env_file_loaded,
            "env_file_keys_count": env_file_keys_count,
            "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            "requires_human_signoff": True,
            "auto_activate": False,
        },
    )

    return RunResult(
        e_run_id=effective_run_id,
        mode=mode,
        lane=lane,
        task=task,
        out_dir=str(resolved_out),
        proposal_path=str(proposal_path),
        prediction_file=str(pred_file_path),
        prediction_sha256=proposal["prediction_sha256"],
        falsification_report_path=str(report_file_path),
        protected_locks_untouched=lock_check.untouched,
        elapsed_sec=elapsed_sec,
        agent_cmd=cmd,
        max_budget_usd=max_budget_usd,
        observed_cost_usd=observed_cost_usd,
        cost_tracking_mode=cost_tracking_mode,
        observed_tokens=observed_tokens,
        last_message_path=last_message_path_str,
        timed_out_after_deliverables=timed_out_after_deliverables,
        env_file_loaded=env_file_loaded,
        env_file_keys_count=env_file_keys_count,
    )


def _load_cooldown_state(state_path: Path) -> dict[str, float]:
    if not state_path.is_file():
        return {}
    try:
        doc = strict_load_json(state_path)
    except Exception:
        return {}
    raw = doc.get("last_run_epoch") if isinstance(doc, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}


def _save_cooldown_state(state_path: Path, last_run_epoch: dict[str, float]) -> None:
    atomic_write_json(state_path, {"updated_at": utc_now_iso(), "last_run_epoch": last_run_epoch})


def _load_sidecar_state(sidecar_path: Path) -> dict[str, Any] | None:
    if not sidecar_path.is_file():
        return None
    try:
        doc = strict_load_json(sidecar_path)
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _collect_evidence_read_only_paths(alert: dict[str, Any]) -> list[Path]:
    ev = alert.get("evidence") or {}
    candidates: list[str] = []
    for key in ("t0_promotion_path", "candidate_artifacts_root"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())
    for item in ev.get("eval_receipts_paths") or []:
        if isinstance(item, str) and item.strip():
            candidates.append(item.strip())
    seen: set[str] = set()
    existing: list[Path] = []
    for raw in candidates:
        p = Path(raw).expanduser().resolve()
        s = str(p)
        if s not in seen and p.exists():
            seen.add(s)
            existing.append(p)
    return existing


_NON_RETRYABLE_ERRORS = (
    Rule0ViolationError,
    ProtectedLockTamperError,
    AnchorLeakageError,
    IsolationViolationError,
)


def consume_alerts(
    *,
    alerts_dir: Path | str,
    workspace_root: Path | str = DEFAULT_WORKSPACE_ROOT,
    cooldown_sec: int = DEFAULT_COOLDOWN_SEC,
    max_runs: int = 1,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    read_only_paths: Sequence[Path | str] = (),
    protect_locks: Sequence[Path | str] = (),
    agent_cmd: Sequence[str] | str | None = None,
    env_file: Path | str | None = None,
    retry_failed: bool = False,
    allow_isolated_research_arm: bool = False,
    research_arm_declaration: str | None = None,
    skill_path: Path | None = None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Consume `open` `ruler-alert-v1` alerts without adding unknown fields to shared alert JSON files.

    Runtime state (in_progress/failed/attempts/proposal paths) is recorded strictly in
    `<workspace_root>/_consumer_state/<alert_id>.json`. The shared `ruler_alert.json` only ever
    keeps its exact 12 closed-set contract keys, updating `status` to `"proposed"` upon success.
    """
    if cooldown_sec < 0:
        raise ValueError(f"cooldown_sec must be >= 0, got {cooldown_sec}")
    if max_runs < 1:
        raise ValueError(f"max_runs must be >= 1, got {max_runs}")
    resolved_cmd_for_env = resolve_agent_cmd(agent_cmd)
    _, consume_parsed_env, _ = _resolve_env_file_plan(resolved_cmd_for_env, env_file)
    consume_sensitive_values = _collect_sensitive_env_values(consume_parsed_env)

    alerts_root = Path(alerts_dir).expanduser().resolve()
    if not alerts_root.is_dir():
        raise FileNotFoundError(f"Alerts directory does not exist: {alerts_root}")

    ws_root = Path(workspace_root).expanduser().resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    sidecar_dir = ws_root / "_consumer_state"
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    lock_file = alerts_root / ".e_agent_consume.lock"
    cooldown_file = ws_root / ".e_agent_cooldown.json"

    with lock_file.open("a+", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConcurrentConsumerError(
                f"Another e-agent consume-alerts process holds lock {lock_file}"
            ) from exc

        try:
            cooldown_map = _load_cooldown_state(cooldown_file)
            candidates: list[tuple[str, str, Path, dict[str, Any]]] = []
            skipped_non_open = 0
            skipped_failed: list[dict[str, Any]] = []
            invalid_files: list[dict[str, str]] = []

            for path in sorted(alerts_root.glob("*.json")):
                if path.name.startswith("."):
                    continue
                try:
                    doc = validate_ruler_alert(strict_load_json(path))
                except Exception as exc:
                    invalid_files.append({"path": str(path), "error": str(exc)})
                    continue
                if doc["status"] != "open":
                    skipped_non_open += 1
                    continue
                candidates.append((doc["created_at"], doc["alert_id"], path, doc))

            candidates.sort(key=lambda item: (item[0], item[1], item[2].name))

            processed = 0
            proposed = 0
            failed = 0
            skipped_cooldown: list[dict[str, Any]] = []
            results: list[dict[str, Any]] = []

            for _, _, alert_path, alert_doc in candidates:
                if processed >= max_runs:
                    break

                alert_id = alert_doc["alert_id"]
                lane = alert_doc["lane"]
                task = alert_doc["task"]
                sidecar_path = sidecar_dir / f"{alert_id}.json"
                prev_sidecar = _load_sidecar_state(sidecar_path)

                if prev_sidecar is not None and prev_sidecar.get("status") == "failed":
                    is_retryable = bool(prev_sidecar.get("retryable", False))
                    if not retry_failed or not is_retryable:
                        skipped_failed.append(
                            {
                                "alert_id": alert_id,
                                "alert_path": str(alert_path),
                                "sidecar_path": str(sidecar_path),
                                "error_type": prev_sidecar.get("error_type"),
                                "retryable": is_retryable,
                                "attempts": prev_sidecar.get("attempts", 1),
                            }
                        )
                        continue

                key = f"{lane}:{task}"
                current_ts = now_epoch if now_epoch is not None else time.time()
                last_ts = cooldown_map.get(key)
                if last_ts is not None and (current_ts - last_ts) < cooldown_sec:
                    remaining = round(cooldown_sec - (current_ts - last_ts), 2)
                    skipped_cooldown.append(
                        {
                            "alert_id": alert_id,
                            "alert_path": str(alert_path),
                            "lane": lane,
                            "task": task,
                            "cooldown_remaining_sec": remaining,
                        }
                    )
                    continue

                processed += 1
                attempts = int(prev_sidecar.get("attempts", 0)) + 1 if prev_sidecar else 1
                e_run_id = _generate_run_id(lane, task, alert_id)
                out_dir = ws_root / e_run_id
                started_at = utc_now_iso()

                # Record in_progress strictly in the isolated sidecar (NEVER mutate shared ruler_alert.json!).
                atomic_write_json(
                    sidecar_path,
                    {
                        "alert_id": alert_id,
                        "alert_path": str(alert_path),
                        "lane": lane,
                        "task": task,
                        "status": "in_progress",
                        "e_run_id": e_run_id,
                        "workspace_dir": str(out_dir),
                        "started_at": started_at,
                        "attempts": attempts,
                        "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                    },
                )

                try:
                    ev_paths = _collect_evidence_read_only_paths(alert_doc)
                    merged_ro: list[Path] = []
                    seen_ro: set[str] = set()
                    for raw_p in [*read_only_paths, *ev_paths]:
                        rp = Path(raw_p).expanduser().resolve()
                        if str(rp) not in seen_ro:
                            seen_ro.add(str(rp))
                            merged_ro.append(rp)

                    run_res = run_e_agent_session(
                        mode="alert",
                        lane=lane,
                        task=task,
                        out_dir=out_dir,
                        read_only_paths=merged_ro,
                        protect_locks=protect_locks,
                        workspace_root=ws_root,
                        from_ruler_id=alert_doc["ruler_id"],
                        alert=alert_doc,
                        e_run_id=e_run_id,
                        timeout_sec=timeout_sec,
                        max_budget_usd=max_budget_usd,
                        agent_cmd=agent_cmd,
                        env_file=env_file,
                        allow_isolated_research_arm=allow_isolated_research_arm,
                        research_arm_declaration=research_arm_declaration,
                        skill_path=skill_path,
                    )
                except (
                    Rule0ViolationError,
                    ProtectedLockTamperError,
                    IsolationViolationError,
                    OverfitGuardError,
                    AnchorLeakageError,
                    BudgetExceededError,
                    AgentExecutionError,
                    ContractError,
                    OSError,
                    ValueError,
                ) as exc:
                    retryable = not isinstance(exc, _NON_RETRYABLE_ERRORS)
                    redacted_error = _redact_text(str(exc), consume_sensitive_values)
                    atomic_write_json(
                        sidecar_path,
                        _redact_obj(
                            {
                                "alert_id": alert_id,
                                "alert_path": str(alert_path),
                                "lane": lane,
                                "task": task,
                                "status": "failed",
                                "e_run_id": e_run_id,
                                "workspace_dir": str(out_dir),
                                "started_at": started_at,
                                "finished_at": utc_now_iso(),
                                "attempts": attempts,
                                "retryable": retryable,
                                "error_type": type(exc).__name__,
                                "error": redacted_error,
                                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                            },
                            consume_sensitive_values,
                        ),
                    )
                    cooldown_map[key] = current_ts
                    _save_cooldown_state(cooldown_file, cooldown_map)

                    failed += 1
                    results.append(
                        _redact_obj(
                            {
                                "alert_id": alert_id,
                                "alert_path": str(alert_path),
                                "sidecar_path": str(sidecar_path),
                                "lane": lane,
                                "task": task,
                                "status": "failed",
                                "retryable": retryable,
                                "attempts": attempts,
                                "e_run_id": e_run_id,
                                "error_type": type(exc).__name__,
                                "error": redacted_error,
                            },
                            consume_sensitive_values,
                        )
                    )
                    continue

                # Update ONLY the contract-compliant `status` field in shared ruler_alert.json (exact 12 keys).
                updated_alert = {k: alert_doc[k] for k in RULER_ALERT_KEYS}
                updated_alert["status"] = "proposed"
                validate_ruler_alert(updated_alert)
                atomic_write_json(alert_path, updated_alert)

                atomic_write_json(
                    sidecar_path,
                    _redact_obj(
                        {
                            "alert_id": alert_id,
                            "alert_path": str(alert_path),
                            "lane": lane,
                            "task": task,
                            "status": "proposed",
                            "e_run_id": e_run_id,
                            "workspace_dir": str(out_dir),
                            "started_at": started_at,
                            "finished_at": utc_now_iso(),
                            "attempts": attempts,
                            "proposal_path": run_res.proposal_path,
                            "prediction_file": run_res.prediction_file,
                            "prediction_sha256": run_res.prediction_sha256,
                            "protected_locks_untouched": run_res.protected_locks_untouched,
                            "timed_out_after_deliverables": run_res.timed_out_after_deliverables,
                            "max_budget_usd": run_res.max_budget_usd,
                            "observed_cost_usd": run_res.observed_cost_usd,
                            "cost_tracking_mode": run_res.cost_tracking_mode,
                            "observed_tokens": run_res.observed_tokens,
                            "last_message_path": run_res.last_message_path,
                            "env_file_loaded": run_res.env_file_loaded,
                            "env_file_keys_count": run_res.env_file_keys_count,
                            "budget_enforced_mode": run_res.budget_enforced_mode,
                            "requires_human_signoff": True,
                            "auto_activate": False,
                        },
                        consume_sensitive_values,
                    ),
                )

                cooldown_map[key] = current_ts
                _save_cooldown_state(cooldown_file, cooldown_map)

                proposed += 1
                results.append(
                    _redact_obj(
                        {
                            "alert_id": alert_id,
                            "alert_path": str(alert_path),
                            "sidecar_path": str(sidecar_path),
                            "lane": lane,
                            "task": task,
                            "status": "proposed",
                            "attempts": attempts,
                            "e_run_id": e_run_id,
                            "run": run_res.to_dict(),
                        },
                        consume_sensitive_values,
                    )
                )

            return _redact_obj(
                {
                    "alerts_dir": str(alerts_root),
                    "workspace_root": str(ws_root),
                    "sidecar_dir": str(sidecar_dir),
                    "processed": processed,
                    "proposed": proposed,
                    "failed": failed,
                    "skipped_cooldown": skipped_cooldown,
                    "skipped_failed": skipped_failed,
                    "skipped_non_open": skipped_non_open,
                    "invalid_files": invalid_files,
                    "results": results,
                    "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                    "requires_human_signoff": True,
                    "auto_activate": False,
                },
                consume_sensitive_values,
            )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
