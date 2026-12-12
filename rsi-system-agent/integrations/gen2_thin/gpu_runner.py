"""Cross-host dynamic GPU borrowing, native PyTorch VRAM guard, and OOM failover for Gen 2."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import subprocess
from threading import Event, Lock, Thread
import time
from uuid import uuid4

from ._control_plane import is_standby_control_plane, reject_gpu16_nfs_on_standby
from ._gpu import GpuLedger, SITES, Site, TargetBusy, current_host
from ._host import identifier, read_object, write_object
from .boundary import CUDA, DISK4, is_gpu16_nfs_path, mount_arg
from .box import DEFAULT_IMAGE, TASK_RUNTIME_MOUNT, TASK_RUNTIME_SITE, Docker, Limits
from .progress import sanitize_line

POOL_80G_HOSTS: tuple[str, ...] = ("gpu52", "gpu81", "gpu16", "gpu03")
BAD_CARDS: dict[str, frozenset[int]] = {"gpu16": frozenset({2})}

DEFAULT_SELF_USER = "zengzhitao"
LARGE_GPU_THRESHOLD_MIB = 40 * 1024        # >= 40.0 GiB large GPU (aligns with machines.py)
SHARE_MAX_UTIL_PCT = 65                    # strict util < 65% (aligns with machines.py)
SHARE_MIN_FREE_LARGE_MIB = 12 * 1024       # 12.0 GiB min free on >= 40 GiB cards
SHARE_MIN_FREE_SMALL_MIB = 8 * 1024        # 8.0 GiB min free on < 40 GiB cards
MAX_SHARE_PROCESSES = 3                    # > 3 active compute processes (>= 4) rejected as crowded_processes

EMPTY_USED_THRESHOLD_MIB = 2 * 1024
IDLE_UTIL_THRESHOLD_PCT = 5
NON_ALLOCATOR_OVERHEAD_MIB = 1536  # 1.5 GiB CUDA context / non-PyTorch allocator cushion on shared cards

TIER_EMPTY = 1
TIER_SELF_SHARED = 2
TIER_OTHER_SHARED = 3
# Backward-compatible aliases for legacy imports
TIER_IDLE_SERVING = TIER_SELF_SHARED
TIER_ACTIVE_SHARED = TIER_OTHER_SHARED

TIER_NAMES = {
    TIER_EMPTY: "empty",
    TIER_SELF_SHARED: "self_shared",
    TIER_OTHER_SHARED: "other_shared",
}
DEFAULT_RESERVE_GIB = {
    TIER_EMPTY: 2.0,
    TIER_SELF_SHARED: 4.0,
    TIER_OTHER_SHARED: 6.0,
}
MIN_RESERVE_GIB = {
    TIER_EMPTY: 2.0,
    TIER_SELF_SHARED: 4.0,
    TIER_OTHER_SHARED: 6.0,
}

_UNKNOWN_OWNER_TOKENS = frozenset({"", "?", "unknown", "none", "null", "-"})

MAX_FRACTION = 0.98
DEFAULT_TIMEOUT_SEC = 1800
DEFAULT_MAX_RETRIES = 2
DEFAULT_PROBE_TIMEOUT_SEC = 10
DEFAULT_MAX_CONCURRENT_JOBS = 1

_NOT_FOUND_RE = re.compile(r"No such (?:container|object):")
_SERVING_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sglang", re.compile(r"sglang|sgl[_-]diffusion", re.IGNORECASE)),
    ("vllm", re.compile(r"\bvllm\b|vllm::", re.IGNORECASE)),
    ("llama-server", re.compile(r"llama[-_]server", re.IGNORECASE)),
    ("triton", re.compile(r"tritonserver", re.IGNORECASE)),
    ("tgi", re.compile(r"text-generation-launcher|\btgi\b", re.IGNORECASE)),
    ("ollama", re.compile(r"\bollama\b", re.IGNORECASE)),
    ("lmdeploy", re.compile(r"\blmdeploy\b", re.IGNORECASE)),
)
_CONTAINER_SERVING_RE = re.compile(
    r"sglang|sgl[_-]diffusion|vllm|llama[-_]server|triton|ollama|lmdeploy|serving|\btgi\b",
    re.IGNORECASE,
)
_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$", re.IGNORECASE)
_SERVING_PY_MODULES = (
    ("sglang", ("sglang.", "sgl_diffusion")),
    ("vllm", ("vllm.entrypoints", "vllm.engine")),
    ("lmdeploy", ("lmdeploy.serve",)),
)
_OOM_LOG_RE = re.compile(
    r"CUDA out of memory|torch\.OutOfMemoryError|\bOutOfMemoryError\b|"
    r"CUDA_ERROR_OUT_OF_MEMORY|CUBLAS_STATUS_ALLOC_FAILED|"
    r"CUDA error:\s*out of memory|HIP out of memory|std::bad_alloc",
    re.IGNORECASE,
)
_NON_OOM_EXC_RE = re.compile(
    r"^(?:ValueError|TypeError|KeyError|IndexError|AttributeError|AssertionError|"
    r"ZeroDivisionError|FileNotFoundError|ImportError|ModuleNotFoundError|SyntaxError):",
)

_REMOTE_PROBE_SCRIPT = r"""
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits || exit 1
echo "===APPS==="
if apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null); then
  echo "APPS_OK"
  printf '%s\n' "$apps"
else
  echo "APPS_ERR"
fi
echo "===PROC==="
echo "PROC_V2"
pids=$(printf '%s\n' "${apps:-}" | awk -F',' 'NF>=2{gsub(/^[ \t]+|[ \t]+$/,"",$2); if($2~/^[0-9]+$/) print $2}' | sort -u)
if [ -n "$pids" ]; then
  dmap=$(docker ps --no-trunc --format '{{.ID}}\t{{.Names}}\t{{.Image}}' 2>/dev/null || true)
  for p in $pids; do
    puser=$(ps -o user:32= -p "$p" 2>/dev/null | tr -d ' \t\r\n' || true)
    cmd=$(tr '\0' '\037' < "/proc/$p/cmdline" 2>/dev/null || true)
    cg=$(grep -m1 -oE '[0-9a-f]{64}' "/proc/$p/cgroup" 2>/dev/null || true)
    cname=""; cimg=""
    if [ -n "$cg" ] && [ -n "$dmap" ]; then
      line=$(printf '%s\n' "$dmap" | awk -F'\t' -v id="$cg" '$1==id{print $2 "\t" $3; exit}')
      cname=$(printf '%s' "$line" | cut -f1)
      cimg=$(printf '%s' "$line" | cut -f2)
    fi
    printf '%s\t%s\t\t%s\t%s\t%s\n' "$p" "$puser" "$cname" "$cimg" "$cmd"
  done
fi
""".strip()


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_shared_disk_path(path: Path | str, *, shared_root: Path | None = None) -> bool:
    """Return True iff `path` resolves strictly beneath the cross-host shared disk root."""
    raw_root = Path(shared_root) if shared_root is not None else DISK4
    if is_standby_control_plane():
        reject_gpu16_nfs_on_standby(path, label="shared_disk_path")
        if is_gpu16_nfs_path(raw_root):
            return False
        root = raw_root.resolve()
    else:
        if is_gpu16_nfs_path(raw_root) and current_host() != "gpu16" and not is_gpu16_nfs_path(path):
            return False
        root = raw_root.resolve()
    try:
        resolved = Path(path).resolve()
        return resolved != root and resolved.is_relative_to(root)
    except OSError:
        return False


def strict_bool(value, name: str, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be a boolean")


def _parse_strict_int(val: str) -> int | None:
    cleaned = str(val or "").strip()
    if not cleaned or cleaned.startswith("[") or not cleaned.isdecimal():
        return None
    return int(cleaned)


def _normalize_self_users(self_user: str | None) -> frozenset[str]:
    raw = DEFAULT_SELF_USER if self_user is None else str(self_user)
    users = {u.strip().lower() for u in raw.split(",") if u.strip()}
    return frozenset(users) if users else frozenset({DEFAULT_SELF_USER})


def _clean_owner_token(raw: str) -> str:
    tok = str(raw or "").strip()
    if tok.lower() in _UNKNOWN_OWNER_TOKENS:
        return ""
    return tok


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    process_name: str
    used_mib: int | None
    argv: tuple[str, ...] = ()
    container_name: str = ""
    container_image: str = ""
    user: str = ""
    container_owner: str = ""

    def effective_owner(self) -> str:
        """Resolve process owner strictly from host OS username (`ps`); untrusted container labels are never trusted."""
        u = _clean_owner_token(self.user)
        # Only a non-root, non-numeric host OS username is accepted as a verified user identity.
        if u and u.lower() != "root" and not u.isdecimal():
            return u
        if u.lower() == "root":
            return "root"
        return ""

    def is_self_owner(self, self_users: frozenset[str]) -> bool:
        """Return True iff owner is positively identified and in self_users (fail-closed on unknown/root)."""
        owner = self.effective_owner().lower()
        return bool(owner) and owner in self_users

    def service_tag(self) -> str | None:
        """Identify serving process strictly from container metadata, executable basename, or python -m entrypoint."""
        for src in (self.container_name, self.container_image):
            if src:
                for tag, pat in _SERVING_TAG_PATTERNS:
                    if pat.search(src):
                        return tag
                if _CONTAINER_SERVING_RE.search(src):
                    return "serving"
        exe = os.path.basename(self.process_name.strip())
        for tag, pat in _SERVING_TAG_PATTERNS:
            if pat.search(exe):
                return tag
        if self.argv:
            a0 = os.path.basename(self.argv[0].strip())
            for tag, pat in _SERVING_TAG_PATTERNS:
                if pat.search(a0):
                    return tag
            if _PYTHON_BIN_RE.match(a0) or _PYTHON_BIN_RE.match(exe):
                # Inspect ONLY `-m <module>` entrypoint, never arbitrary flag values like `--model /path/sglang`.
                for idx, tok in enumerate(self.argv[1:], start=1):
                    if tok == "-m" and idx + 1 < len(self.argv):
                        mod = self.argv[idx + 1].strip().lower()
                        for tag, prefixes in _SERVING_PY_MODULES:
                            if any(mod == p.rstrip(".") or mod.startswith(p) for p in prefixes):
                                return tag
                        break
                    if not tok.startswith("-"):
                        # Positional script path: only accept known serving launcher scripts inside serving packages.
                        norm = tok.replace("\\", "/").lower()
                        if norm.endswith(("/sglang/launch_server.py", "/vllm/entrypoints/openai/api_server.py")):
                            return "sglang" if "sglang" in norm else "vllm"
                        break
        return None

    def is_serving(self) -> bool:
        return self.service_tag() is not None


@dataclass(frozen=True)
class RawGpuCard:
    host: str
    index: int
    uuid: str
    model: str
    total_mib: int | None
    used_mib: int | None
    free_mib: int | None
    util_pct: int | None
    processes: tuple[GpuProcess, ...] = ()
    apps_known: bool = True


def is_bad_card(host: str, index: int) -> bool:
    return int(index) in BAD_CARDS.get(str(host).lower(), frozenset())


def parse_exclude_spec(excludes: list[str] | tuple[str, ...] | None) -> tuple[set[tuple[str, int]], set[str]]:
    host_idx: set[tuple[str, int]] = set()
    uuids: set[str] = set()
    for raw in excludes or ():
        item = str(raw or "").strip()
        if not item:
            continue
        if item.startswith("GPU-"):
            uuids.add(item)
        elif ":" in item:
            h, _, idx_s = item.partition(":")
            if h.strip() and idx_s.strip().isdecimal():
                host_idx.add((h.strip().lower(), int(idx_s.strip())))
    return host_idx, uuids


def _validate_vram_args(
    need_gb, reserve_gb, max_gb, *, require_positive_need: bool
) -> tuple[float, float | None, float | None]:
    if need_gb is None or isinstance(need_gb, bool) or not isinstance(need_gb, (int, float)):
        raise ValueError("need_gb must be a number")
    need_val = float(need_gb)
    if not math.isfinite(need_val) or (need_val <= 0 if require_positive_need else need_val < 0):
        raise ValueError("need_gb must be positive" if require_positive_need else "need_gb must be >= 0")
    res_val = None
    if reserve_gb is not None:
        if isinstance(reserve_gb, bool) or not isinstance(reserve_gb, (int, float)) or not math.isfinite(reserve_gb):
            raise ValueError("reserve_gb must be a finite number")
        res_val = float(reserve_gb)
        if res_val < MIN_RESERVE_GIB[TIER_EMPTY]:
            raise ValueError(f"reserve_gb must be >= {MIN_RESERVE_GIB[TIER_EMPTY]} GiB")
    max_val = None
    if max_gb is not None:
        if isinstance(max_gb, bool) or not isinstance(max_gb, (int, float)) or not math.isfinite(max_gb) or max_gb <= 0:
            raise ValueError("max_gb must be a positive finite number")
        max_val = float(max_gb)
        if need_val > 0 and max_val < need_val:
            raise ValueError("max_gb must be >= need_gb")
    return need_val, res_val, max_val


def compute_reserve_mib(tier: int, reserve_gb: float | None = None) -> int:
    min_gib = MIN_RESERVE_GIB[tier]
    if reserve_gb is None:
        eff_gib = DEFAULT_RESERVE_GIB[tier]
    else:
        val = float(reserve_gb)
        if not math.isfinite(val) or val < MIN_RESERVE_GIB[TIER_EMPTY]:
            raise ValueError(f"reserve_gb must be >= {MIN_RESERVE_GIB[TIER_EMPTY]} GiB")
        eff_gib = max(min_gib, val)
    return int(round(eff_gib * 1024))


def compute_budget_and_fraction(
    usable_mib: int,
    total_mib: int,
    *,
    max_gb: float | None = None,
) -> tuple[int, float]:
    """Compute hard allocator budget_mib (<= usable_mib) and floor-rounded fraction without upward clamping."""
    cap_mib = max(0, int(usable_mib))
    if cap_mib <= 0 or total_mib <= 0:
        return 0, 0.0
    budget_mib = min(cap_mib, int(math.floor(float(max_gb) * 1024))) if max_gb is not None else cap_mib
    if budget_mib <= 0:
        return 0, 0.0
    floored = math.floor((budget_mib / float(total_mib)) * 10000.0) / 10000.0
    fraction = min(MAX_FRACTION, floored)
    if fraction <= 0.0:
        return 0, 0.0
    return int(budget_mib), round(fraction, 4)


def detect_oom_from_log(text: str) -> tuple[bool, str | None]:
    """Detect uncaught CUDA/allocator OOM from final error tail, avoiding false positives after recovered OOM."""
    if not text:
        return False, None
    tail = text[-8192:]
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    if not lines:
        return False, None
    # If the final traceback ended in a non-OOM Python exception, do not misclassify earlier caught OOM logs.
    last_lines = lines[-40:]
    for ln in reversed(last_lines):
        if _OOM_LOG_RE.search(ln):
            m = _OOM_LOG_RE.search(ln)
            return True, f"log_oom:{m.group(0)[:60]}"
        if _NON_OOM_EXC_RE.match(ln):
            return False, None
    return False, None


def parse_probe_output(host: str, stdout: str) -> list[RawGpuCard]:
    """Parse batched nvidia-smi + /proc + docker ps output; fail-closed on missing apps or [N/A] fields."""
    gpu_sec, sep_apps, rest = stdout.partition("===APPS===")
    apps_sec, _, proc_sec = rest.partition("===PROC===") if sep_apps else ("", "", "")

    apps_lines = [ln.strip() for ln in apps_sec.splitlines() if ln.strip()]
    apps_known = bool(sep_apps and apps_lines and apps_lines[0] == "APPS_OK")

    proc_lines = [ln for ln in proc_sec.splitlines() if ln.strip()]
    is_proc_v2 = bool(proc_lines and proc_lines[0].strip() == "PROC_V2")
    if is_proc_v2:
        proc_lines = proc_lines[1:]

    proc_meta: dict[int, tuple[str, str, str, str, tuple[str, ...]]] = {}
    for line in proc_lines:
        if is_proc_v2:
            parts = line.split("\t", 5)
            if parts and parts[0].strip().isdecimal():
                pid = int(parts[0].strip())
                puser = parts[1].strip() if len(parts) >= 2 else ""
                cowner = parts[2].strip() if len(parts) >= 3 else ""
                cname = parts[3].strip() if len(parts) >= 4 else ""
                cimg = parts[4].strip() if len(parts) >= 5 else ""
                raw_cmd = parts[5] if len(parts) >= 6 else ""
                argv = tuple(tok for tok in raw_cmd.split("\x1f") if tok) if "\x1f" in raw_cmd else tuple(raw_cmd.split())
                proc_meta[pid] = (puser, cowner, cname, cimg, argv)
        else:
            parts = line.split("\t", 3)
            if parts and parts[0].strip().isdecimal():
                pid = int(parts[0].strip())
                cname = parts[1].strip() if len(parts) >= 2 else ""
                cimg = parts[2].strip() if len(parts) >= 3 else ""
                raw_cmd = parts[3] if len(parts) >= 4 else ""
                argv = tuple(tok for tok in raw_cmd.split("\x1f") if tok) if "\x1f" in raw_cmd else tuple(raw_cmd.split())
                proc_meta[pid] = ("", "", cname, cimg, argv)

    apps_by_uuid: dict[str, list[GpuProcess]] = {}
    if apps_known:
        for line in apps_lines[1:]:
            # Fail-closed: any malformed, truncated, or [N/A]/error compute-apps line invalidates apps_known
            # so cards are marked telemetry_unknown instead of silently falling back to 0-process Tier 1 empty.
            if "," not in line or line.startswith("["):
                apps_known = False
                break
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4 or not parts[0] or parts[0].startswith("["):
                apps_known = False
                break
            pid = _parse_strict_int(parts[1])
            if pid is None:
                apps_known = False
                break
            puser, _cowner, cname, cimg, argv = proc_meta.get(pid, ("", "", "", "", ()))
            proc_name = ", ".join(parts[2:-1]) if len(parts) > 4 else parts[2]
            apps_by_uuid.setdefault(parts[0], []).append(
                GpuProcess(
                    pid=pid,
                    process_name=proc_name,
                    used_mib=_parse_strict_int(parts[-1]),
                    argv=argv,
                    container_name=cname,
                    container_image=cimg,
                    user=puser,
                )
            )

    cards: list[RawGpuCard] = []
    for line in gpu_sec.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7 or not parts[0].isdecimal():
            continue
        uuid = parts[1]
        cards.append(
            RawGpuCard(
                host=host,
                index=int(parts[0]),
                uuid=uuid,
                model=parts[2],
                total_mib=_parse_strict_int(parts[3]),
                used_mib=_parse_strict_int(parts[4]),
                free_mib=_parse_strict_int(parts[5]),
                util_pct=_parse_strict_int(parts[6]),
                processes=tuple(apps_by_uuid.get(uuid, ())),
                apps_known=apps_known,
            )
        )
    return cards


def probe_host_gpus(
    host: str,
    *,
    local_host: str | None = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SEC,
    runner=subprocess.run,
) -> dict:
    site = SITES.get(host)
    if site is None:
        return {"host": host, "ok": False, "error": f"unknown_host:{host}", "cards": []}
    is_local = (local_host or current_host()) == host
    cmd = ["sh", "-c", _REMOTE_PROBE_SCRIPT] if is_local else [*site.ssh, _REMOTE_PROBE_SCRIPT]
    try:
        res = runner(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, check=False)
    except subprocess.TimeoutExpired:
        return {"host": host, "ok": False, "error": f"probe_timeout:{timeout}s", "cards": []}
    except OSError as exc:
        return {"host": host, "ok": False, "error": f"probe_os_error:{exc}", "cards": []}
    if res.returncode != 0:
        err = sanitize_line(res.stderr or res.stdout or f"rc={res.returncode}", max_len=160)
        tag = "ssh_unreachable" if res.returncode == 255 else f"rc={res.returncode}"
        return {"host": host, "ok": False, "error": f"{tag}:{err}", "cards": []}
    cards = parse_probe_output(host, res.stdout)
    if not cards:
        return {"host": host, "ok": False, "error": "empty_nvidia_smi_output", "cards": []}
    return {"host": host, "ok": True, "error": None, "cards": cards}


def _opt_strict_bool(value, name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be a boolean")


def _summarize_processes(
    processes: tuple[GpuProcess, ...],
    *,
    self_users: frozenset[str] = frozenset({DEFAULT_SELF_USER}),
) -> dict:
    """Sanitized process summary for container-visible probe output (zero raw argv/cmdline)."""
    tags: set[str] = set()
    owners: set[str] = set()
    serving_count = 0
    other_count = 0
    self_count = 0
    non_self_count = 0
    unknown_owner_count = 0
    used_mib = 0
    for p in processes:
        tag = p.service_tag()
        if tag is not None:
            serving_count += 1
            tags.add(tag)
        else:
            other_count += 1
            tags.add("other")
        owner = p.effective_owner()
        if owner:
            owners.add(owner)
        else:
            unknown_owner_count += 1
            owners.add("unknown")
        if p.is_self_owner(self_users):
            self_count += 1
        else:
            non_self_count += 1
        if p.used_mib is not None:
            used_mib += p.used_mib
    return {
        "pid_count": len(processes),
        "serving_count": serving_count,
        "other_count": other_count,
        "self_count": self_count,
        "non_self_count": non_self_count,
        "unknown_owner_count": unknown_owner_count,
        "owners": sorted(owners),
        "used_mib": used_mib,
        "service_tags": sorted(tags),
    }


def _zero_card_row(
    base: dict,
    tier_name: str,
    reason: str,
    *,
    borrowed_unallocated_mib: int = 0,
    effective_free_mib: int = 0,
) -> dict:
    return {
        **base,
        "tier": None,
        "tier_name": tier_name,
        "status": reason,
        "reserve_mib": 0,
        "non_allocator_overhead_mib": 0,
        "borrowed_unallocated_mib": borrowed_unallocated_mib,
        "effective_free_mib": effective_free_mib,
        "usable_mib": 0,
        "budget_mib": 0,
        "fraction": 0.0,
        "eligible": False,
        "reason": reason,
    }


def classify_card(
    card: RawGpuCard,
    *,
    need_gb: float = 0.0,
    reserve_gb: float | None = None,
    max_gb: float | None = None,
    allow_idle_serving: bool = True,
    allow_active_share: bool = False,
    allow_self_share: bool | None = None,
    allow_other_share: bool | None = None,
    legacy_idle_serving_only: bool = False,
    self_user: str = DEFAULT_SELF_USER,
    max_share_util_pct: int | float = SHARE_MAX_UTIL_PCT,
    min_share_free_large_mib: int = SHARE_MIN_FREE_LARGE_MIB,
    min_share_free_small_mib: int = SHARE_MIN_FREE_SMALL_MIB,
    max_share_processes: int = MAX_SHARE_PROCESSES,
    excluded_hi: set[tuple[str, int]] = frozenset(),
    excluded_uuids: set[str] = frozenset(),
    leased_hi: set[tuple[str, int]] = frozenset(),
    leased_uuids: set[str] = frozenset(),
    borrow_slots: list[dict] = (),
) -> dict:
    host_l = card.host.lower()
    self_users = _normalize_self_users(self_user)
    base = {
        "host": host_l,
        "gpu_index": card.index,
        "gpu_uuid": card.uuid,
        "gpu_model": card.model,
        "total_mib": card.total_mib,
        "used_mib": card.used_mib,
        "free_mib": card.free_mib,
        "util_pct": card.util_pct,
        "processes_summary": _summarize_processes(card.processes, self_users=self_users),
    }
    if is_bad_card(host_l, card.index):
        return _zero_card_row(base, "excluded_bad_card", "excluded_bad_card")
    if (host_l, card.index) in excluded_hi or card.uuid in excluded_uuids:
        return _zero_card_row(base, "excluded", "excluded_by_caller")
    if (host_l, card.index) in leased_hi or card.uuid in leased_uuids:
        return _zero_card_row(base, "leased_exclusive", "leased_exclusive")
    if (
        not card.apps_known
        or card.total_mib is None
        or card.used_mib is None
        or card.free_mib is None
        or card.util_pct is None
        or card.total_mib <= 0
    ):
        return _zero_card_row(base, "telemetry_unknown", "telemetry_unknown")

    proc_used_by_container: dict[str, int] = {}
    for p in card.processes:
        if p.container_name and p.used_mib is not None:
            proc_used_by_container[p.container_name] = proc_used_by_container.get(p.container_name, 0) + p.used_mib
    borrowed_unallocated_mib = GpuLedger.unallocated_borrow_mib(
        list(borrow_slots), host_l, card.index, card.uuid, proc_used_by_container=proc_used_by_container,
    )
    effective_free_mib = max(0, card.free_mib - borrowed_unallocated_mib)

    if not card.processes:
        # 0 processes: either pure empty (Tier 1) or explicit hard-rejected orphan card
        if card.used_mib >= EMPTY_USED_THRESHOLD_MIB:
            return _zero_card_row(
                base, "orphan_vram", "orphan_vram",
                borrowed_unallocated_mib=borrowed_unallocated_mib, effective_free_mib=effective_free_mib,
            )
        if card.util_pct >= max_share_util_pct:
            return _zero_card_row(
                base, "high_util", "high_util",
                borrowed_unallocated_mib=borrowed_unallocated_mib, effective_free_mib=effective_free_mib,
            )
        if card.util_pct >= IDLE_UTIL_THRESHOLD_PCT:
            return _zero_card_row(
                base, "orphan_util", "orphan_util",
                borrowed_unallocated_mib=borrowed_unallocated_mib, effective_free_mib=effective_free_mib,
            )
        tier = TIER_EMPTY
    else:
        # Non-empty card: enforce wide-tier hard guardrails before ownership tiering
        if card.util_pct >= max_share_util_pct:
            return _zero_card_row(
                base, "high_util", "high_util",
                borrowed_unallocated_mib=borrowed_unallocated_mib, effective_free_mib=effective_free_mib,
            )
        if len(card.processes) > max_share_processes:
            return _zero_card_row(
                base, "crowded_processes", "crowded_processes",
                borrowed_unallocated_mib=borrowed_unallocated_mib, effective_free_mib=effective_free_mib,
            )
        min_share_free_mib = min_share_free_large_mib if card.total_mib >= LARGE_GPU_THRESHOLD_MIB else min_share_free_small_mib
        if effective_free_mib < min_share_free_mib:
            return _zero_card_row(
                base, "below_share_free_floor", "below_share_free_floor",
                borrowed_unallocated_mib=borrowed_unallocated_mib, effective_free_mib=effective_free_mib,
            )
        # Ownership check is fail-closed: any non-self or unknown-owner process falls into Tier 3 (other_shared)
        all_self = all(p.is_self_owner(self_users) for p in card.processes)
        tier = TIER_SELF_SHARED if all_self else TIER_OTHER_SHARED

    legacy_allow_shared = bool(allow_idle_serving or allow_active_share)
    eff_allow_self = legacy_allow_shared if allow_self_share is None else bool(allow_self_share)
    eff_allow_other = legacy_allow_shared if allow_other_share is None else bool(allow_other_share)
    enforce_legacy_idle_scope = bool(
        legacy_idle_serving_only
        and not allow_active_share
        and allow_self_share is None
        and allow_other_share is None
    )

    reserve_mib = compute_reserve_mib(tier, reserve_gb)
    overhead_mib = 0 if tier == TIER_EMPTY else NON_ALLOCATOR_OVERHEAD_MIB
    usable_mib = max(0, effective_free_mib - reserve_mib - overhead_mib)
    need_mib = int(math.ceil(max(0.0, float(need_gb)) * 1024))
    budget_mib, fraction = compute_budget_and_fraction(usable_mib, card.total_mib, max_gb=max_gb)
    effective_cap_mib = int(math.floor(fraction * card.total_mib)) if fraction > 0 else 0

    eligible, reason = True, "eligible"
    if tier == TIER_SELF_SHARED and not eff_allow_self:
        eligible, reason = False, "self_shared_disabled"
    elif tier == TIER_OTHER_SHARED and not eff_allow_other:
        eligible, reason = False, "other_shared_disabled"
    elif (
        tier in (TIER_SELF_SHARED, TIER_OTHER_SHARED)
        and enforce_legacy_idle_scope
        and not (all(p.is_serving() for p in card.processes) and card.util_pct < IDLE_UTIL_THRESHOLD_PCT)
    ):
        eligible, reason = False, "legacy_idle_serving_only"
    elif usable_mib <= 0 or usable_mib < need_mib:
        eligible, reason = False, f"insufficient_vram:usable={usable_mib}MiB<need={need_mib}MiB"
    elif budget_mib <= 0 or fraction <= 0.0 or effective_cap_mib < need_mib:
        eligible, reason = False, f"budget_below_need:cap={effective_cap_mib}MiB<need={need_mib}MiB"

    return {
        **base,
        "tier": tier,
        "tier_name": TIER_NAMES[tier],
        "status": "eligible" if eligible else reason,
        "reserve_mib": reserve_mib,
        "non_allocator_overhead_mib": overhead_mib,
        "borrowed_unallocated_mib": borrowed_unallocated_mib,
        "effective_free_mib": effective_free_mib,
        "usable_mib": usable_mib,
        "budget_mib": budget_mib,
        "effective_cap_mib": effective_cap_mib,
        "fraction": fraction,
        "eligible": eligible,
        "reason": reason,
    }


def rank_eligible_cards(
    cards: list[dict],
    *,
    host_order: tuple[str, ...] = POOL_80G_HOSTS,
    min_preferred_usable_mib: int | None = None,
    max_tier: int | None = None,
) -> list[dict]:
    host_rank = {h: i for i, h in enumerate(host_order)}
    eligible = [
        c for c in cards
        if c.get("eligible")
        and c.get("tier") is not None
        and (max_tier is None or int(c["tier"]) <= int(max_tier))
    ]

    def sort_key(c: dict):
        strictly_bigger = 0 if (min_preferred_usable_mib is None or int(c["usable_mib"]) > int(min_preferred_usable_mib)) else 1
        usable_bucket = -(int(c["usable_mib"]) // 2048)
        return (
            strictly_bigger,
            int(c["tier"]),
            usable_bucket,
            host_rank.get(c["host"], len(host_rank)),
            -int(c["usable_mib"]),
            int(c["gpu_index"]),
        )

    return sorted(eligible, key=sort_key)


def format_probe_table(cards: list[dict], host_results: list[dict]) -> str:
    lines = ["HOST   IDX TIER               UTIL   USED/TOTAL(MiB)   FREE  RES+OH  USABLE  ELIGIBLE  REASON"]
    for c in cards:
        u = f"{c['util_pct']:>3}%" if c["util_pct"] is not None else " N/A"
        used = str(c["used_mib"]) if c["used_mib"] is not None else "?"
        tot = str(c["total_mib"]) if c["total_mib"] is not None else "?"
        free = str(c["free_mib"]) if c["free_mib"] is not None else "?"
        res_oh = c["reserve_mib"] + c["non_allocator_overhead_mib"]
        lines.append(
            f"{c['host']:<6} {c['gpu_index']:>3} {str(c['tier_name']):<18} {u} "
            f"{used:>7}/{tot:<7} {free:>7} {res_oh:>7} {c['usable_mib']:>7}  "
            f"{'YES' if c['eligible'] else 'no ':<8}  {c['reason']}"
        )
    for h in host_results:
        if not h.get("ok"):
            lines.append(f"WARN host={h['host']} probe_failed: {h.get('error')}")
    return "\n".join(lines)


def remove_container_fail_closed(docker: Docker, container_name: str) -> tuple[bool, str | None]:
    """Fail-closed container stop & remove aligned with Item #139 Docker.remove semantics."""
    if not container_name:
        return True, None
    stop_state = docker.stop(container_name)
    if stop_state == "removed":
        return True, None
    if stop_state == "unknown":
        return False, "cleanup_unverified:stop_state=unknown"
    if stop_state == "running":
        try:
            res = docker.read(("docker", "rm", "-f", container_name), timeout=20)
        except (OSError, subprocess.SubprocessError):
            return False, "cleanup_unverified:rm_force_error"
        if res.returncode == 255:
            return False, "cleanup_unverified:rm_ssh_255"
        if res.returncode != 0 and not _NOT_FOUND_RE.search(res.stderr or ""):
            return False, f"cleanup_unverified:rm_rc={res.returncode}"
        if docker.inspect(container_name) != "removed":
            return False, "cleanup_unverified:inspect_not_removed"
        return True, None
    # stop_state == "not_running": delegate to Item #139's fail-closed Docker.remove()
    try:
        removed = docker.remove(container_name)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        removed = False
    return (True, None) if removed else (False, "cleanup_unverified:docker_remove_failed")


def _compact_pool_snapshot(probe_res: dict, *, blacklisted_uuids: set[str] | None = None) -> dict:
    return {
        "timestamp": probe_res["timestamp"],
        "hosts": probe_res["hosts"],
        "blacklisted_uuids": sorted(blacklisted_uuids or ()),
        "cards": [
            {
                "host": c["host"],
                "gpu_index": c["gpu_index"],
                "gpu_uuid": c["gpu_uuid"],
                "tier_name": c["tier_name"],
                "free_mib": c["free_mib"],
                "usable_mib": c["usable_mib"],
                "util_pct": c["util_pct"],
                "reason": c["reason"],
            }
            for c in probe_res["cards"]
        ],
    }


class GpuJobRunner:
    """Host-side cross-machine dynamic GPU borrower with native PyTorch VRAM guard and OOM failover."""

    def __init__(
        self,
        run_dir: Path,
        private_dir: Path,
        *,
        enabled: bool = True,
        default_allow_idle_serving: bool = False,
        self_user: str = DEFAULT_SELF_USER,
        min_free_gib: float | None = None,
        legacy_idle_serving_only: bool = False,
        max_concurrent_jobs: int = DEFAULT_MAX_CONCURRENT_JOBS,
        image: str = DEFAULT_IMAGE,
        image_profile: str = "full",
        public_mounts: dict[str, Path] | None = None,
        assets=None,
        limits: Limits | None = None,
        ledger: GpuLedger | None = None,
        deadline: float | None = None,
        clock=time.time,
        sleep=time.sleep,
        on_log=None,
        probe_host_fn=None,
        docker_factory=None,
        local_host: str | None = None,
    ):
        self.run_dir = Path(run_dir)
        self.private_dir = Path(private_dir)
        self.enabled = bool(enabled)
        self.default_allow_idle_serving = bool(default_allow_idle_serving)
        self.self_user = str(self_user or DEFAULT_SELF_USER).strip() or DEFAULT_SELF_USER
        self.min_free_gib: float | None = float(min_free_gib) if (min_free_gib is not None and float(min_free_gib) > 0) else None
        self.legacy_idle_serving_only = bool(legacy_idle_serving_only)
        self.max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self.image = image
        self.image_profile = image_profile
        self.public_mounts = dict(public_mounts or {})
        self.assets = assets
        self.limits = limits or Limits(cpus=8, memory_gib=48, shm_gib=16, pids=1024)
        self.ledger = ledger if ledger is not None else GpuLedger(clock=clock)
        self.deadline = deadline
        self.clock = clock
        self.sleep = sleep
        self.on_log = on_log
        self._probe_host_fn = probe_host_fn or probe_host_gpus
        self._docker_factory = docker_factory
        self._local_host = local_host
        self.run_exclusions: tuple[str, ...] = ()
        self.lock = Lock()
        self._select_lock = Lock()
        self._closing = Event()
        self._cancel_events: dict[str, Event] = {}
        self._active_procs: dict[str, subprocess.Popen] = {}
        self._active_jobs: set[str] = set()
        self._claimed_gpus: dict[str, str] = {}
        self._unverified_gpus: dict[str, tuple[str, str]] = {}
        self._threads: dict[str, Thread] = {}

    def configure_runtime(
        self,
        *,
        enabled: bool | None = None,
        default_allow_idle_serving: bool | None = None,
        self_user: str | None = None,
        min_free_gib: float | None = None,
        legacy_idle_serving_only: bool | None = None,
        max_concurrent_jobs: int | None = None,
        image: str | None = None,
        image_profile: str | None = None,
        public_mounts: dict[str, Path] | None = None,
        assets=None,
        limits: Limits | None = None,
        ledger: GpuLedger | None = None,
        deadline: float | None = None,
    ) -> None:
        with self.lock:
            if enabled is not None:
                self.enabled = bool(enabled)
            if default_allow_idle_serving is not None:
                self.default_allow_idle_serving = bool(default_allow_idle_serving)
            if self_user is not None and str(self_user).strip():
                self.self_user = str(self_user).strip()
            if min_free_gib is not None:
                mf = float(min_free_gib)
                self.min_free_gib = mf if (math.isfinite(mf) and mf > 0) else None
            if legacy_idle_serving_only is not None:
                self.legacy_idle_serving_only = bool(legacy_idle_serving_only)
            if max_concurrent_jobs is not None:
                if isinstance(max_concurrent_jobs, bool) or not isinstance(max_concurrent_jobs, int) or not 1 <= max_concurrent_jobs <= 8:
                    raise ValueError(f"max_concurrent_jobs must be an integer between 1 and 8, got {max_concurrent_jobs!r}")
                self.max_concurrent_jobs = max_concurrent_jobs
            if image:
                self.image = image
            if image_profile:
                self.image_profile = image_profile
            if public_mounts is not None:
                self.public_mounts = dict(public_mounts)
            if assets is not None:
                self.assets = assets
            if limits is not None:
                self.limits = limits
            if ledger is not None:
                self.ledger = ledger
            if deadline is not None:
                self.deadline = deadline

    @staticmethod
    def _validate_ledger(ledger):
        required = (
            "snapshot",
            "reserve_borrow_slot",
            "release_borrow_slot",
            "mark_borrow_slot_unverified",
            "reap_stale_borrow_slots",
        )
        missing = [name for name in required if not callable(getattr(ledger, name, None))]
        if missing:
            raise TypeError(
                f"GpuJobRunner requires gen2_thin._gpu.GpuLedger-compatible ledger; "
                f"{type(ledger).__module__}.{type(ledger).__qualname__} is missing {missing}"
            )
        return ledger

    @property
    def jobs_root(self) -> Path:
        return self.private_dir / "gpu-jobs"

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_root / identifier(job_id)

    def _receipt_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "receipt.json"

    def _log_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "output.log"

    def _local_name(self) -> str:
        return self._local_host or current_host()

    def _workspace_shared_across_hosts(self) -> bool:
        if not is_shared_disk_path(self.run_dir / "work", shared_root=DISK4):
            return False
        for src in self.public_mounts.values():
            if not is_shared_disk_path(src, shared_root=DISK4):
                return False
        return True

    def _make_docker(self, host: str) -> Docker:
        if self._docker_factory is not None:
            return self._docker_factory(host, self.image, self.image_profile)
        site: Site = SITES[host]
        ssh = () if host == self._local_name() else tuple(site.ssh)
        return Docker(self.image, ssh=ssh, image_profile=self.image_profile)

    def _reap_container(self, host: str, container_name: str) -> bool:
        if host not in SITES:
            return False
        removed = remove_container_fail_closed(self._make_docker(host), container_name)[0]
        if removed:
            with self.lock:
                stale_uuids = [
                    u for u, (h, cname) in self._unverified_gpus.items()
                    if h == host and cname == container_name
                ]
                for u in stale_uuids:
                    self._unverified_gpus.pop(u, None)
        return removed

    def _log_event(self, tag: str, message: str) -> None:
        if callable(self.on_log):
            with suppress(Exception):
                self.on_log(tag, message)

    def _resolve_hosts(self, hosts: list[str] | tuple[str, ...] | None, *, enforce_shared: bool = False) -> tuple[str, ...]:
        if not hosts:
            requested = POOL_80G_HOSTS
        else:
            out, seen = [], set()
            for raw in hosts:
                h = str(raw or "").strip().lower()
                if not h or h in seen:
                    continue
                if h not in SITES:
                    raise ValueError(f"unsupported GPU host: {h!r}")
                seen.add(h)
                out.append(h)
            if not out:
                raise ValueError("hosts list must not be empty")
            requested = tuple(out)
        if enforce_shared and not self._workspace_shared_across_hosts():
            local = self._local_name()
            if local in requested and local in SITES:
                return (local,)
            raise ValueError("workspace or public mounts are not on shared disk4; remote hosts are unreachable")
        return requested

    def _ledger_leases_and_slots(self) -> tuple[set[tuple[str, int]], set[str], list[dict]]:
        # Fail-closed: incompatible or corrupt ledger raises immediately rather than assuming empty.
        self._validate_ledger(self.ledger)
        active_res, borrow_slots = self.ledger.snapshot()
        leased_hi: set[tuple[str, int]] = set()
        leased_uuids: set[str] = set()
        for row in active_res:
            if row.get("exclusive", True) is False:
                continue
            host = str(row.get("host") or "").lower()
            idx = row.get("index") if row.get("index") is not None else row.get("gpu_index")
            if host and isinstance(idx, int):
                leased_hi.add((host, idx))
            uuid = row.get("uuid") or row.get("gpu_uuid")
            if isinstance(uuid, str) and uuid:
                leased_uuids.add(uuid)
        return leased_hi, leased_uuids, borrow_slots

    def _effective_share_free_floors_mib(self) -> tuple[int, int]:
        """Compute per-card-size shareable free-VRAM floors (never looser than wide-tier 12G / 8G)."""
        req_mib = int(round(float(self.min_free_gib) * 1024)) if (self.min_free_gib is not None and self.min_free_gib > 0) else 0
        return max(SHARE_MIN_FREE_LARGE_MIB, req_mib), max(SHARE_MIN_FREE_SMALL_MIB, req_mib)

    def probe(
        self,
        *,
        need_gb: float = 0.0,
        reserve_gb: float | None = None,
        max_gb: float | None = None,
        allow_idle_serving: bool | None = None,
        allow_active_share: bool | None = False,
        allow_self_share: bool | None = None,
        allow_other_share: bool | None = None,
        self_user: str | None = None,
        legacy_idle_serving_only: bool | None = None,
        hosts: list[str] | tuple[str, ...] | None = None,
        exclude_gpus: list[str] | tuple[str, ...] | None = None,
        blacklist_uuids: set[str] | None = None,
        min_preferred_usable_mib: int | None = None,
        enforce_shared: bool = True,
    ) -> dict:
        if self_user is not None:
            raise ValueError("self_user is host-managed and cannot be overridden by request")
        allow_idle = strict_bool(allow_idle_serving, "allow_idle_serving", default=self.default_allow_idle_serving)
        allow_active = strict_bool(allow_active_share, "allow_active_share", default=False)
        opt_self = _opt_strict_bool(allow_self_share, "allow_self_share")
        opt_other = _opt_strict_bool(allow_other_share, "allow_other_share")
        eff_legacy_idle = self.legacy_idle_serving_only if legacy_idle_serving_only is None else bool(legacy_idle_serving_only)
        eff_self_user = self.self_user
        need_val, reserve_gb, max_gb = _validate_vram_args(need_gb, reserve_gb, max_gb, require_positive_need=False)
        large_floor_mib, small_floor_mib = self._effective_share_free_floors_mib()

        target_hosts = self._resolve_hosts(hosts, enforce_shared=enforce_shared)
        excluded_hi, excluded_uuids = parse_exclude_spec([*self.run_exclusions, *(exclude_gpus or ())])
        if blacklist_uuids:
            excluded_uuids |= set(blacklist_uuids)
        leased_hi, leased_uuids, borrow_slots = self._ledger_leases_and_slots()

        host_results: list[dict] = []
        with ThreadPoolExecutor(max_workers=max(1, len(target_hosts)), thread_name_prefix="gen2-gpu-probe") as pool:
            futures = {h: pool.submit(self._probe_host_fn, h, local_host=self._local_host) for h in target_hosts}
            for h in target_hosts:
                try:
                    res = futures[h].result(timeout=DEFAULT_PROBE_TIMEOUT_SEC + 2)
                except Exception as exc:
                    res = {"host": h, "ok": False, "error": f"probe_exception:{exc}", "cards": []}
                host_results.append(res)

        classified: list[dict] = []
        for hres in host_results:
            if not hres.get("ok"):
                continue
            for raw_card in hres.get("cards", ()):
                classified.append(
                    classify_card(
                        raw_card,
                        need_gb=need_val,
                        reserve_gb=reserve_gb,
                        max_gb=max_gb,
                        allow_idle_serving=allow_idle,
                        allow_active_share=allow_active,
                        allow_self_share=opt_self,
                        allow_other_share=opt_other,
                        legacy_idle_serving_only=eff_legacy_idle,
                        self_user=eff_self_user,
                        min_share_free_large_mib=large_floor_mib,
                        min_share_free_small_mib=small_floor_mib,
                        excluded_hi=excluded_hi,
                        excluded_uuids=excluded_uuids,
                        leased_hi=leased_hi,
                        leased_uuids=leased_uuids,
                        borrow_slots=borrow_slots,
                    )
                )

        legacy_shared = bool(allow_idle or allow_active)
        eff_allow_self = legacy_shared if opt_self is None else opt_self
        eff_allow_other = legacy_shared if opt_other is None else opt_other
        max_tier = TIER_OTHER_SHARED if eff_allow_other else (TIER_SELF_SHARED if eff_allow_self else TIER_EMPTY)
        ranked = rank_eligible_cards(
            classified,
            host_order=target_hosts,
            min_preferred_usable_mib=min_preferred_usable_mib,
            max_tier=max_tier,
        )
        host_summary = [
            {"host": h["host"], "ok": bool(h.get("ok")), "error": h.get("error"), "card_count": len(h.get("cards", ()))}
            for h in host_results
        ]
        all_failed = bool(host_summary) and all(not h["ok"] for h in host_summary)
        return {
            "ok": not all_failed,
            "error_code": "all_hosts_probe_failed" if all_failed else None,
            "timestamp": _utc_iso(self.clock()),
            "need_gb": need_val,
            "reserve_gb": reserve_gb,
            "max_gb": max_gb,
            "allow_idle_serving": allow_idle,
            "allow_active_share": allow_active,
            "allow_self_share": eff_allow_self,
            "allow_other_share": eff_allow_other,
            "legacy_idle_serving_only": eff_legacy_idle,
            "min_share_free_large_mib": large_floor_mib,
            "min_share_free_small_mib": small_floor_mib,
            "self_user": eff_self_user,
            "hosts": host_summary,
            "cards": classified,
            "eligible_count": len(ranked),
            "recommended": ranked[0] if ranked else None,
            "table": format_probe_table(classified, host_summary),
        }

    def _write_receipt(self, receipt: dict) -> None:
        path = self._receipt_path(receipt["job_id"])
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_object(path, receipt)

    def _append_log(self, job_id: str, text: str) -> None:
        log_path = self._log_path(job_id)
        log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write(text)
            fh.flush()

    @staticmethod
    def _normalize_cmd(cmd) -> list[str]:
        if isinstance(cmd, str):
            if not cmd.strip():
                raise ValueError("command must not be empty")
            return ["sh", "-c", cmd.strip()]
        if isinstance(cmd, (list, tuple)):
            argv = [str(x) for x in cmd]
            if argv and argv[0] == "--":
                argv = argv[1:]
            if not argv or not argv[0].strip():
                raise ValueError("command must not be empty")
            return argv
        raise ValueError("command must be a non-empty list of arguments or shell string")

    def submit(self, params: dict) -> dict:
        if not self.enabled:
            raise PermissionError("gpu borrowing is disabled for this run")
        if not isinstance(params, dict):
            raise ValueError("gpu.run requires an object payload")
        if self._closing.is_set():
            raise ValueError("gpu runner is shutting down")

        need_gb, reserve_gb, max_gb = _validate_vram_args(
            params.get("need_gb"), params.get("reserve_gb"), params.get("max_gb"), require_positive_need=True,
        )

        timeout_sec = int(params.get("timeout_sec") or DEFAULT_TIMEOUT_SEC)
        if timeout_sec <= 0 or timeout_sec > 86400:
            raise ValueError("timeout_sec must be between 1 and 86400")

        max_retries = params.get("max_retries", DEFAULT_MAX_RETRIES)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or not 0 <= max_retries <= 8:
            raise ValueError("max_retries must be an integer between 0 and 8")

        if "self_user" in params and params.get("self_user") is not None:
            raise ValueError("self_user is host-managed and cannot be overridden by request")
        allow_idle = strict_bool(params.get("allow_idle_serving"), "allow_idle_serving", default=self.default_allow_idle_serving)
        allow_active = strict_bool(params.get("allow_active_share"), "allow_active_share", default=False)
        allow_self = _opt_strict_bool(params.get("allow_self_share"), "allow_self_share")
        allow_other = _opt_strict_bool(params.get("allow_other_share"), "allow_other_share")
        eff_legacy_idle = self.legacy_idle_serving_only
        hosts = list(self._resolve_hosts(params.get("hosts"), enforce_shared=True))
        self._validate_ledger(self.ledger)
        exclude_gpus = list(params.get("exclude_gpus") or ())
        cmd = self._normalize_cmd(params.get("cmd"))
        resume_cmd = self._normalize_cmd(params["resume_cmd"]) if params.get("resume_cmd") else None

        job_id = "gjob-" + uuid4().hex[:12]
        now = float(self.clock())
        job_deadline_epoch = min(now + timeout_sec, self.deadline) if self.deadline is not None else (now + timeout_sec)
        if now >= job_deadline_epoch:
            raise ValueError("run deadline has already passed")

        with self.lock:
            if len(self._active_jobs) >= self.max_concurrent_jobs:
                raise ValueError(f"max concurrent gpu jobs ({self.max_concurrent_jobs}) reached")
            self._active_jobs.add(job_id)

        try:
            self._job_dir(job_id).mkdir(mode=0o700, parents=True, exist_ok=True)
            self._log_path(job_id).touch(exist_ok=True)
            receipt = {
                "ok": True,
                "job_id": job_id,
                "state": "queued",
                "created_at": _utc_iso(now),
                "created_at_epoch": round(now, 3),
                "deadline_epoch": round(job_deadline_epoch, 3),
                "started_at": None,
                "finished_at": None,
                "exit_code": None,
                "error_code": None,
                "message": None,
                "cleanup_verified": True,
                "cleanup_warnings": [],
                "spec": {
                    "need_gb": need_gb,
                    "reserve_gb": reserve_gb,
                    "max_gb": max_gb,
                    "timeout_sec": timeout_sec,
                    "max_retries": max_retries,
                    "allow_idle_serving": allow_idle,
                    "allow_active_share": allow_active,
                    "allow_self_share": allow_self,
                    "allow_other_share": allow_other,
                    "legacy_idle_serving_only": eff_legacy_idle,
                    "hosts": hosts,
                    "exclude_gpus": exclude_gpus,
                    "cmd": cmd,
                    "resume_cmd": resume_cmd,
                },
                "current_attempt": 0,
                "attempts": [],
                "latest_pool_snapshot": None,
            }
            self._write_receipt(receipt)
            cancel_ev = Event()
            thread = Thread(target=self._run_job, args=(receipt, cancel_ev, job_deadline_epoch), daemon=True, name=f"gen2-gpu-{job_id}")
            with self.lock:
                self._cancel_events[job_id] = cancel_ev
                self._threads[job_id] = thread
            thread.start()
        except Exception:
            with self.lock:
                self._active_jobs.discard(job_id)
                self._claimed_gpus.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                self._threads.pop(job_id, None)
            raise
        self._log_event("GPU_JOB_SUBMIT", f"job={job_id} need_gb={need_gb} allow_idle={allow_idle} max_retries={max_retries}")
        return {"ok": True, "job_id": job_id, "state": "queued"}

    def status(self, job_id: str, *, log_offset: int | None = None, log_max_bytes: int = 65536) -> dict:
        jid = identifier(str(job_id or ""))
        path = self._receipt_path(jid)
        if not path.is_file():
            raise ValueError(f"unknown gpu job: {jid}")
        doc = read_object(path, "gpu job receipt")
        if log_offset is not None:
            off = max(0, int(log_offset))
            cap = max(1, min(262144, int(log_max_bytes)))
            lpath = self._log_path(jid)
            chunk, next_off, eof = "", off, True
            if lpath.is_file():
                size = lpath.stat().st_size
                with lpath.open("rb") as fh:
                    fh.seek(off)
                    raw = fh.read(cap)
                next_off = off + len(raw)
                chunk = raw.decode("utf-8", errors="replace")
                eof = next_off >= size
            doc["log_chunk"] = chunk
            doc["next_log_offset"] = next_off
            doc["log_eof"] = eof
        return doc

    def cancel(self, job_id: str) -> dict:
        jid = identifier(str(job_id or ""))
        path = self._receipt_path(jid)
        if not path.is_file():
            raise ValueError(f"unknown gpu job: {jid}")
        with self.lock:
            ev = self._cancel_events.get(jid)
            proc = self._active_procs.get(jid)
        if ev is not None:
            ev.set()
        if proc is not None and proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
        doc = read_object(path, "gpu job receipt")
        return {"ok": True, "job_id": jid, "state": doc.get("state"), "cancel_requested": ev is not None}

    def list_jobs(self) -> dict:
        rows = []
        if self.jobs_root.is_dir():
            for path in sorted(self.jobs_root.glob("*/receipt.json")):
                with suppress(OSError, ValueError):
                    doc = read_object(path, "gpu job receipt")
                    rows.append({
                        "job_id": doc.get("job_id"),
                        "state": doc.get("state"),
                        "created_at": doc.get("created_at"),
                        "finished_at": doc.get("finished_at"),
                        "exit_code": doc.get("exit_code"),
                        "attempts": len(doc.get("attempts") or ()),
                        "error_code": doc.get("error_code"),
                        "cleanup_verified": doc.get("cleanup_verified", True),
                    })
        rows.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        return {"ok": True, "jobs": rows}

    def close(self, *, join_timeout: float = 25.0) -> None:
        self._closing.set()
        with self.lock:
            for ev in self._cancel_events.values():
                ev.set()
            for proc in self._active_procs.values():
                if proc.poll() is None:
                    with suppress(OSError):
                        proc.terminate()
            threads = list(self._threads.items())
        deadline = time.monotonic() + max(0.5, float(join_timeout))
        for jid, th in threads:
            rem = max(0.05, deadline - time.monotonic())
            th.join(timeout=rem)
            if th.is_alive():
                with suppress(OSError, ValueError):
                    rec = read_object(self._receipt_path(jid), "gpu job receipt")
                    rec.update(ok=False, state="failed", error_code="cleanup_unverified", cleanup_verified=False)
                    rec.setdefault("cleanup_warnings", []).append("host_shutdown_before_teardown_completed")
                    self._write_receipt(rec)

    def _resolve_target_assets(self, docker: Docker, host: str) -> dict[str, Path]:
        if self.assets is None:
            return {}
        if getattr(self.assets, "visible", None):
            return self.assets.shared_mount(docker)
        if hasattr(self.assets, "resolve_for_host"):
            planned = self.assets.resolve_for_host(host)
        elif hasattr(self.assets, "mounts") and host == self._local_name():
            planned = {t: Path(r["path"]) for t, r in (self.assets.mounts() or {}).items() if isinstance(r, dict) and r.get("path")}
        else:
            planned = {}
        verified: dict[str, Path] = {}
        for target, path in planned.items():
            real = docker.read(("realpath", "-e", str(path)), timeout=8)
            if real.returncode == 0 and real.stdout.strip() == str(path):
                verified[target] = path
        return verified

    def _create_ephemeral_container(
        self,
        docker: Docker,
        *,
        host: str,
        container_name: str,
        command: list[str],
        scratch: Path,
        card: dict | None,
        timeout_sec: int,
    ) -> str:
        standby = is_standby_control_plane()
        if standby:
            reject_gpu16_nfs_on_standby(self.run_dir / "work", label="gpu_job_work")
            reject_gpu16_nfs_on_standby(scratch, label="gpu_job_scratch")
        tmp_dir, var_tmp = docker.ensure_scratch_tmp(scratch)
        binds: list[tuple[Path, str, bool]] = [
            (self.run_dir / "work", "/work", False),
            (scratch, "/scratch", False),
            (tmp_dir, "/tmp", False),
            (var_tmp, "/var/tmp", False),
        ]
        if docker.image_profile != "vllm":
            py_env = docker.resolve_python_env()
            binds.append((py_env, "/python-env", True))
            if str(py_env) != "/python-env":
                # Preserve exact runtime path so console scripts (e.g. torchrun) shebangs resolve inside container.
                binds.append((py_env, str(py_env), True))
            cuda_src = docker.resolve_cuda_source()
            if docker.read(("test", "-x", str(cuda_src / "bin/nvcc"))).returncode:
                raise RuntimeError("CUDA devel is unavailable on target worker")
            binds.append((cuda_src, str(CUDA), True))

        extra_mounts: dict[str, Path] = {t: Path(s) for t, s in self.public_mounts.items()}
        extra_mounts.update(self._resolve_target_assets(docker, host))
        for target, src in sorted(extra_mounts.items(), key=lambda kv: (kv[0].count("/"), kv[0])):
            if standby:
                reject_gpu16_nfs_on_standby(src, label=f"gpu_job_mount:{target}")
            if not docker.ssh:
                if src.exists():
                    binds.append((src, target, True))
            elif (not standby and src.resolve().is_relative_to(DISK4)) or docker.read(("test", "-e", str(src)), timeout=6).returncode == 0:
                binds.append((src, target, True))

        uid, gid = docker.worker_user()
        limits = self.limits
        blas_threads = str(min(limits.cpus, 8))
        base_path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        env_path = f"/python-env/bin:{CUDA}/bin:{base_path}" if docker.image_profile != "vllm" else base_path
        env_pairs = [
            ("USER", "agent"),
            ("LOGNAME", "agent"),
            ("HOME", "/scratch/home"),
            ("PATH", env_path),
            ("GEN2_IMAGE_PROFILE", docker.image_profile),
            ("OMP_NUM_THREADS", str(limits.cpus)),
            ("OPENBLAS_NUM_THREADS", blas_threads),
            ("MKL_NUM_THREADS", blas_threads),
        ]
        if TASK_RUNTIME_MOUNT in {target for _, target, _ in binds}:
            env_pairs.append(("PYTHONPATH", TASK_RUNTIME_SITE))
        if card is not None:
            alloc_conf = f"expandable_segments:True,per_process_memory_fraction:{card['fraction']:.4f}"
            env_pairs.extend([
                ("NVIDIA_DRIVER_CAPABILITIES", "compute,utility"),
                ("PYTORCH_ALLOC_CONF", alloc_conf),
                ("PYTORCH_CUDA_ALLOC_CONF", alloc_conf),
                ("RSI_GPU_MEM_FRACTION", f"{card['fraction']:.4f}"),
                ("RSI_GPU_MAX_MIB", str(card["budget_mib"])),
                ("RSI_GPU_HOST", str(card["host"])),
                ("RSI_GPU_INDEX", str(card["gpu_index"])),
                ("RSI_GPU_UUID", str(card["gpu_uuid"])),
                ("RSI_GPU_FREE_MIB", str(card["free_mib"])),
                ("RSI_GPU_RESERVE_MIB", str(card["reserve_mib"])),
                ("RSI_GPU_OVERHEAD_MIB", str(card["non_allocator_overhead_mib"])),
                ("RSI_GPU_TOTAL_MIB", str(card["total_mib"])),
            ])
        if docker.image_profile != "vllm":
            env_pairs.append(("CUDA_HOME", str(CUDA)))

        args = [
            "create", "--pull=never", "--name", container_name,
            "--label", "rsi.gen2.thin=1",
            "--label", "rsi.gen2.ephemeral_gpu=1" if card is not None else "rsi.gen2.turn0=1",
            "--network=none", f"--user={uid}:{gid}",
            "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
            "--pids-limit", str(limits.pids),
            "--memory", f"{limits.memory_gib}g", "--shm-size", f"{limits.shm_gib}g",
            "--cpus", str(limits.cpus),
            "--log-driver=json-file", "--log-opt", "max-size=50m", "--log-opt", "max-file=2",
            "--read-only", "--init", "--workdir", "/work",
            "--entrypoint", "/bin/sh",
        ]
        if card is not None:
            args.extend(("--runtime=nvidia", "--gpus", Docker.gpu_device_arg({"gpu_uuid": card["gpu_uuid"]})))
        for k, v in env_pairs:
            args.extend(("-e", f"{k}={v}"))
        recursive_ro = docker.supports_bind_recursive()
        for source, target, read_only in binds:
            args.extend(("--mount", mount_arg(source, target, read_only, recursive_readonly=recursive_ro)))
        init_sh = (
            'mkdir -p /scratch/home /tmp /var/tmp '
            '"${TMPDIR:-/scratch/tmp}" "${XDG_CACHE_HOME:-/scratch/.cache}" '
            '"${TRITON_CACHE_DIR:-/scratch/.triton}" "${TORCH_EXTENSIONS_DIR:-/scratch/.torch_ext}" '
            '"${PIP_CACHE_DIR:-/scratch/.pip}"; exec "$@"'
        )
        wrapped_cmd = ["-c", init_sh, "--", "/usr/bin/timeout", "--kill-after=5s", f"{max(1, int(timeout_sec))}s", *command]
        return docker.call(*args, docker.image, *wrapped_cmd, timeout=30)

    def _fresh_card_and_reserve(
        self,
        *,
        job_id: str,
        container_name: str,
        chosen: dict,
        spec: dict,
        expires_at: float,
    ) -> tuple[str, dict]:
        """Second real-time probe on selected host + atomic GpuLedger borrow slot reservation."""
        host = chosen["host"]
        fresh_probe = self._probe_host_fn(host, local_host=self._local_host, timeout=DEFAULT_PROBE_TIMEOUT_SEC)
        if not fresh_probe.get("ok"):
            raise TargetBusy(f"pre-start probe failed on {host}: {fresh_probe.get('error')}")
        raw = next((c for c in fresh_probe.get("cards", ()) if c.uuid == chosen["gpu_uuid"]), None)
        if raw is None:
            raise TargetBusy(f"selected GPU {chosen['gpu_uuid']} disappeared on {host}")
        large_floor_mib, small_floor_mib = self._effective_share_free_floors_mib()
        fresh_cls = classify_card(
            raw,
            need_gb=spec["need_gb"],
            reserve_gb=spec["reserve_gb"],
            max_gb=spec["max_gb"],
            allow_idle_serving=spec["allow_idle_serving"],
            allow_active_share=spec["allow_active_share"],
            allow_self_share=spec.get("allow_self_share"),
            allow_other_share=spec.get("allow_other_share"),
            legacy_idle_serving_only=bool(spec.get("legacy_idle_serving_only", self.legacy_idle_serving_only)),
            self_user=self.self_user,
            min_share_free_large_mib=large_floor_mib,
            min_share_free_small_mib=small_floor_mib,
            borrow_slots=(),  # Ledger lock will deduct existing borrow slots atomically below.
        )
        if not fresh_cls["eligible"]:
            raise TargetBusy(f"selected GPU no longer eligible on pre-start probe: {fresh_cls['reason']}")

        proc_used = {}
        for p in raw.processes:
            if p.container_name and p.used_mib is not None:
                proc_used[p.container_name] = proc_used.get(p.container_name, 0) + p.used_mib
        need_mib = int(math.ceil(spec["need_gb"] * 1024))
        slot_id, admitted_budget, adjusted_usable = self.ledger.reserve_borrow_slot(
            host=host,
            gpu_index=fresh_cls["gpu_index"],
            gpu_uuid=fresh_cls["gpu_uuid"],
            job_id=job_id,
            run_id=self.run_dir.name,
            container_name=container_name,
            fresh_usable_mib=fresh_cls["usable_mib"],
            requested_budget_mib=fresh_cls["budget_mib"],
            need_mib=need_mib,
            expires_at=expires_at,
            proc_used_by_container=proc_used,
        )
        effective_usable = min(adjusted_usable, admitted_budget)
        final_budget, final_frac = compute_budget_and_fraction(
            effective_usable, fresh_cls["total_mib"], max_gb=spec["max_gb"],
        )
        effective_cap_mib = int(math.floor(final_frac * fresh_cls["total_mib"])) if final_frac > 0 else 0
        if fresh_cls["tier"] in (TIER_SELF_SHARED, TIER_OTHER_SHARED):
            min_floor = large_floor_mib if fresh_cls["total_mib"] >= LARGE_GPU_THRESHOLD_MIB else small_floor_mib
            adjusted_eff_free = adjusted_usable + fresh_cls["reserve_mib"] + fresh_cls["non_allocator_overhead_mib"]
            if adjusted_eff_free < min_floor:
                self.ledger.release_borrow_slot(slot_id)
                raise TargetBusy(f"below_share_free_floor: adjusted_effective_free={adjusted_eff_free}MiB < {min_floor}MiB")
        if final_budget < need_mib or final_frac <= 0.0 or effective_cap_mib < need_mib:
            self.ledger.release_borrow_slot(slot_id)
            raise TargetBusy(f"final allocator cap below need (cap={effective_cap_mib}MiB < need={need_mib}MiB)")
        admitted_card = {
            **fresh_cls,
            "usable_mib": adjusted_usable,
            "budget_mib": final_budget,
            "effective_cap_mib": effective_cap_mib,
            "fraction": final_frac,
        }
        return slot_id, admitted_card

    def _run_attempt(
        self,
        job_id: str,
        attempt_no: int,
        chosen: dict,
        spec: dict,
        command: list[str],
        deadline_epoch: float,
        cancel_ev: Event,
        *,
        prereserved: tuple[str, dict, str] | None = None,
        prestart_error: str | None = None,
        container_name: str | None = None,
    ) -> dict:
        host = chosen["host"]
        docker = None
        container_name = container_name or (prereserved[2] if prereserved is not None else f"gen2-gpu-{job_id[-8:]}-a{attempt_no}-{uuid4().hex[:6]}")
        started_epoch = float(self.clock())
        attempt = {
            "attempt": attempt_no,
            "host": host,
            "gpu_index": chosen["gpu_index"],
            "gpu_uuid": chosen["gpu_uuid"],
            "gpu_model": chosen["gpu_model"],
            "tier": chosen["tier"],
            "tier_name": chosen["tier_name"],
            "free_mib": chosen["free_mib"],
            "reserve_mib": chosen["reserve_mib"],
            "non_allocator_overhead_mib": chosen["non_allocator_overhead_mib"],
            "usable_mib": chosen["usable_mib"],
            "budget_mib": chosen["budget_mib"],
            "total_mib": chosen["total_mib"],
            "fraction": chosen["fraction"],
            "vram_guard": None,
            "container_name": container_name,
            "command": command,
            "started_at": _utc_iso(started_epoch),
            "finished_at": None,
            "duration_s": None,
            "exit_code": None,
            "timed_out": False,
            "cancelled": False,
            "oom_detected": False,
            "prestart_rejected": False,
            "failover_reason": None,
            "cleanup_verified": True,
            "cleanup_warning": None,
            "scratch_cleanup_verified": True,
            "scratch_path": None,
        }

        slot_id = prereserved[0] if prereserved is not None else None
        card_uuid = prereserved[1]["gpu_uuid"] if prereserved is not None else chosen["gpu_uuid"]
        scratch = None
        create_attempted = False
        create_uncertain = False
        timed_out = False
        cancelled = False
        log_path = self._log_path(job_id)
        log_start_offset = 0

        try:
            docker = self._make_docker(host)
            log_start_offset = log_path.stat().st_size if log_path.is_file() else 0
            if prestart_error is not None:
                attempt["prestart_rejected"] = True
                attempt["failover_reason"] = f"prestart_rejected:{prestart_error}"
                self._append_log(job_id, f"[rsi gpu run] pre-start check rejected {host}:{chosen['gpu_index']}: {prestart_error}\n")
                return attempt
            if cancel_ev.is_set() or self._closing.is_set():
                cancelled = True
                attempt["cancelled"] = True
                return attempt
            rem_sec = int(deadline_epoch - self.clock())
            if rem_sec <= 1:
                timed_out = True
                attempt["timed_out"] = True
                return attempt

            if prereserved is not None:
                slot_id, card, _ = prereserved
            else:
                try:
                    slot_id, card = self._fresh_card_and_reserve(
                        job_id=job_id, container_name=container_name, chosen=chosen, spec=spec, expires_at=deadline_epoch,
                    )
                except TargetBusy as exc:
                    attempt["prestart_rejected"] = True
                    attempt["failover_reason"] = f"prestart_rejected:{exc}"
                    self._append_log(job_id, f"[rsi gpu run] pre-start check rejected {host}:{chosen['gpu_index']}: {exc}\n")
                    return attempt

            attempt.update(
                free_mib=card["free_mib"],
                usable_mib=card["usable_mib"],
                budget_mib=card["budget_mib"],
                fraction=card["fraction"],
                vram_guard={
                    "mechanism": "pytorch_native_alloc_conf",
                    "env_keys": ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"],
                    "scope": "per_process_pytorch_allocator_only",
                    "budget_mib": card["budget_mib"],
                    "fraction": card["fraction"],
                    "reserve_mib": card["reserve_mib"],
                    "non_allocator_overhead_mib": card["non_allocator_overhead_mib"],
                    "multi_process_unbounded_warning": True,
                    "non_pytorch_unbounded_warning": True,
                },
            )

            self._append_log(
                job_id,
                f"\n=== [rsi gpu run] job={job_id} attempt={attempt_no} host={host} "
                f"gpu={card['gpu_index']} ({card['gpu_uuid']}) tier={card['tier_name']} "
                f"free={card['free_mib']}MiB reserve={card['reserve_mib']}MiB "
                f"overhead={card['non_allocator_overhead_mib']}MiB usable={card['usable_mib']}MiB "
                f"budget={card['budget_mib']}MiB fraction={card['fraction']:.4f} "
                f"container={container_name} ===\n",
            )
            log_start_offset = log_path.stat().st_size if log_path.is_file() else 0

            if cancel_ev.is_set() or self._closing.is_set():
                cancelled = True
                attempt["cancelled"] = True
                return attempt
            rem_sec = int(deadline_epoch - self.clock())
            if rem_sec <= 1:
                timed_out = True
                attempt["timed_out"] = True
                return attempt

            scratch = docker.stage_scratch(f"gpu-{job_id[-8:]}-a{attempt_no}")
            attempt["scratch_path"] = str(scratch)
            create_attempted = True
            try:
                self._create_ephemeral_container(
                    docker, host=host, container_name=container_name, command=command,
                    scratch=scratch, card=card, timeout_sec=rem_sec,
                )
            except (subprocess.TimeoutExpired, OSError):
                create_uncertain = True
                raise

            with log_path.open("ab") as log_fh:
                proc = docker.attach(container_name, log_fh)
                with self.lock:
                    self._active_procs[job_id] = proc
                hard_watchdog = deadline_epoch + 15.0
                while proc.poll() is None:
                    if cancel_ev.is_set() or self._closing.is_set():
                        cancelled = True
                        with suppress(OSError):
                            proc.terminate()
                        with suppress(OSError, subprocess.SubprocessError):
                            docker.stop(container_name)
                        break
                    if self.clock() >= hard_watchdog:
                        timed_out = True
                        with suppress(OSError):
                            proc.terminate()
                        with suppress(OSError, subprocess.SubprocessError):
                            docker.stop(container_name)
                        break
                    self.sleep(0.2)
                with suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=10)
                rc = proc.returncode
                if rc is None:
                    with suppress(OSError):
                        proc.kill()
                    with suppress(subprocess.TimeoutExpired, OSError):
                        proc.wait(timeout=5)
                    rc = proc.returncode if proc.returncode is not None else -9

            now_after = float(self.clock())
            if not cancelled and (rc == 124 or (rc == 137 and now_after >= deadline_epoch - 2.0)):
                timed_out = True

            attempt["exit_code"] = int(rc)
            attempt["timed_out"] = timed_out
            attempt["cancelled"] = cancelled

            if not cancelled and not timed_out and rc != 0:
                tail = ""
                if log_path.is_file():
                    with log_path.open("rb") as fh:
                        size = log_path.stat().st_size
                        fh.seek(max(log_start_offset, size - 65536))
                        tail = fh.read().decode("utf-8", errors="replace")
                oom_hit, reason = detect_oom_from_log(tail)
                if oom_hit:
                    attempt["oom_detected"] = True
                    attempt["failover_reason"] = reason
                elif rc == 137 and hasattr(docker, "inspect_oom_killed") and docker.inspect_oom_killed(container_name):
                    attempt["oom_detected"] = True
                    attempt["failover_reason"] = "docker_oom_killed_137"
        except Exception as exc:
            attempt["exit_code"] = -1
            attempt["failover_reason"] = f"container_launch_error:{type(exc).__name__}"
            with suppress(OSError):
                self._append_log(job_id, f"[rsi gpu run] attempt error: {exc}\n")
        finally:
            with self.lock:
                self._active_procs.pop(job_id, None)
            if create_uncertain and docker is not None:
                remove_container_fail_closed(docker, container_name)
                verified, warn = False, "cleanup_unverified:create_transport_uncertain"
            elif create_attempted and docker is not None:
                verified, warn = remove_container_fail_closed(docker, container_name)
            else:
                verified, warn = True, None
            attempt["cleanup_verified"] = bool(verified)
            attempt["cleanup_warning"] = warn

            if scratch is not None and docker is not None:
                try:
                    docker.remove_scratch(scratch)
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    attempt["scratch_cleanup_verified"] = False
                    s_warn = f"scratch_cleanup_unverified:{type(exc).__name__}"
                    attempt["cleanup_warning"] = f"{warn}; {s_warn}" if warn else s_warn

            if not verified:
                with suppress(OSError):
                    self._append_log(job_id, f"[rsi gpu run] WARNING: {attempt['cleanup_warning']}\n")
                if slot_id:
                    with suppress(OSError, ValueError):
                        self.ledger.mark_borrow_slot_unverified(
                            slot_id, attempt["cleanup_warning"] or "cleanup_unverified",
                            scratch_path=str(scratch) if scratch else None,
                        )
                with self.lock:
                    if card_uuid:
                        self._unverified_gpus[card_uuid] = (host, container_name)
                    self._claimed_gpus.pop(job_id, None)
            else:
                if slot_id:
                    with suppress(OSError, ValueError):
                        self.ledger.release_borrow_slot(slot_id)
                with self.lock:
                    self._claimed_gpus.pop(job_id, None)

            finished_epoch = float(self.clock())
            attempt["finished_at"] = _utc_iso(finished_epoch)
            attempt["duration_s"] = round(max(0.0, finished_epoch - started_epoch), 3)
        return attempt

    def _run_job(self, receipt: dict, cancel_ev: Event, deadline_epoch: float) -> None:
        job_id = receipt["job_id"]
        spec = receipt["spec"]
        blacklist_uuids: set[str] = set()
        prev_usable_mib: int | None = None
        max_attempts = 1 + int(spec["max_retries"])
        last_probe: dict | None = None

        try:
            receipt["state"] = "running"
            receipt["started_at"] = _utc_iso(self.clock())
            self._write_receipt(receipt)

            # Bounded async stale-slot cleanup runs here in background, never blocking synchronous gpu.probe.
            with suppress(OSError, ValueError):
                self.ledger.reap_stale_borrow_slots(self._reap_container, budget_sec=4.0)

            attempt_no = 0
            prestart_skips = 0
            while attempt_no < max_attempts:
                with self._select_lock:
                    if cancel_ev.is_set() or self._closing.is_set():
                        receipt.update(state="cancelled", error_code="cancelled", message="job cancelled before attempt start")
                        break
                    if self.clock() >= deadline_epoch - 1.0:
                        receipt.update(state="timeout", error_code="deadline_reached", message="job deadline reached")
                        break

                    with self.lock:
                        in_use_uuids = set(self._claimed_gpus.values()) | set(self._unverified_gpus.keys())
                    probe_res = self.probe(
                        need_gb=spec["need_gb"],
                        reserve_gb=spec["reserve_gb"],
                        max_gb=spec["max_gb"],
                        allow_idle_serving=spec["allow_idle_serving"],
                        allow_active_share=spec["allow_active_share"],
                        allow_self_share=spec.get("allow_self_share"),
                        allow_other_share=spec.get("allow_other_share"),
                        legacy_idle_serving_only=bool(spec.get("legacy_idle_serving_only", self.legacy_idle_serving_only)),
                        hosts=spec["hosts"],
                        exclude_gpus=spec["exclude_gpus"],
                        blacklist_uuids=blacklist_uuids | in_use_uuids,
                        min_preferred_usable_mib=prev_usable_mib,
                        enforce_shared=True,
                    )
                    last_probe = probe_res
                    if cancel_ev.is_set() or self._closing.is_set():
                        receipt.update(state="cancelled", error_code="cancelled", message="job cancelled during probe")
                        break
                    if self.clock() >= deadline_epoch - 1.0:
                        receipt.update(state="timeout", error_code="deadline_reached", message="job deadline reached during probe")
                        break

                    chosen = probe_res.get("recommended")
                    if chosen is None:
                        receipt["latest_pool_snapshot"] = _compact_pool_snapshot(
                            probe_res, blacklisted_uuids=blacklist_uuids | in_use_uuids,
                        )
                        err_code = "all_hosts_probe_failed" if probe_res.get("error_code") == "all_hosts_probe_failed" else "no_eligible_gpu"
                        receipt.update(
                            state="failed",
                            error_code=err_code,
                            message=f"{err_code} for need_gb={spec['need_gb']} (attempt {attempt_no + 1}/{max_attempts}, blacklisted={len(blacklist_uuids)})",
                        )
                        self._append_log(job_id, f"[rsi gpu run] {receipt['message']}\n")
                        break

                    attempt_no += 1
                    receipt["current_attempt"] = attempt_no
                    self._write_receipt(receipt)

                    container_name = f"gen2-gpu-{job_id[-8:]}-a{attempt_no}-{uuid4().hex[:6]}"
                    prereserved: tuple[str, dict, str] | None = None
                    prestart_err: str | None = None
                    try:
                        slot_id, admitted_card = self._fresh_card_and_reserve(
                            job_id=job_id,
                            container_name=container_name,
                            chosen=chosen,
                            spec=spec,
                            expires_at=deadline_epoch,
                        )
                        with self.lock:
                            self._claimed_gpus[job_id] = admitted_card["gpu_uuid"]
                        prereserved = (slot_id, admitted_card, container_name)
                    except TargetBusy as exc:
                        prestart_err = str(exc)

                prereserved_handed_off = False
                try:
                    cmd_for_attempt = spec["resume_cmd"] if (attempt_no > 1 and spec.get("resume_cmd")) else spec["cmd"]
                    prereserved_handed_off = True
                    attempt = self._run_attempt(
                        job_id, attempt_no, chosen, spec, cmd_for_attempt, deadline_epoch, cancel_ev,
                        prereserved=prereserved, prestart_error=prestart_err, container_name=container_name,
                    )
                except Exception:
                    if prereserved is not None and not prereserved_handed_off:
                        with suppress(OSError, ValueError):
                            self.ledger.release_borrow_slot(prereserved[0])
                        with self.lock:
                            self._claimed_gpus.pop(job_id, None)
                    raise
                receipt["attempts"].append(attempt)
                receipt["exit_code"] = attempt["exit_code"]
                if not attempt["cleanup_verified"]:
                    receipt["cleanup_verified"] = False
                if attempt.get("cleanup_warning"):
                    receipt["cleanup_warnings"].append(attempt["cleanup_warning"])
                self._write_receipt(receipt)

                # Pre-start race/degradation rejected before container creation: blacklist and try another card.
                if attempt["prestart_rejected"] and prestart_skips < 4:
                    prestart_skips += 1
                    attempt_no -= 1
                    blacklist_uuids.add(chosen["gpu_uuid"])
                    continue

                # Fail-closed: unverified cleanup forbids succeeded state AND forbids OOM retry.
                if not attempt["cleanup_verified"]:
                    receipt.update(
                        state="failed",
                        error_code="cleanup_unverified",
                        message=attempt["cleanup_warning"] or "container cleanup could not be verified",
                    )
                    break

                if attempt["cancelled"] or cancel_ev.is_set():
                    receipt.update(state="cancelled", error_code="cancelled", message="job cancelled by caller")
                    break
                if attempt["timed_out"]:
                    receipt.update(state="timeout", error_code="attempt_timeout", message=f"attempt {attempt_no} timed out")
                    break
                if attempt["exit_code"] == 0:
                    receipt.update(state="succeeded", error_code=None, message=None)
                    break

                if attempt["oom_detected"] and attempt_no < max_attempts:
                    blacklist_uuids.add(chosen["gpu_uuid"])
                    prev_usable_mib = int(attempt["usable_mib"])
                    self._append_log(
                        job_id,
                        f"[rsi gpu run] OOM detected ({attempt['failover_reason']}) on "
                        f"{chosen['host']}:{chosen['gpu_index']} (usable={prev_usable_mib}MiB); "
                        f"blacklisting and retrying ({attempt_no + 1}/{max_attempts})...\n",
                    )
                    self._log_event("GPU_JOB_FAILOVER", f"job={job_id} from={chosen['host']}:{chosen['gpu_index']} reason={attempt['failover_reason']}")
                    continue

                receipt["state"] = "failed"
                if attempt["oom_detected"]:
                    receipt["error_code"] = "oom_retries_exhausted"
                    receipt["message"] = f"OOM persisted after {attempt_no} attempt(s); last={attempt['failover_reason']}"
                    if last_probe is not None:
                        receipt["latest_pool_snapshot"] = _compact_pool_snapshot(last_probe, blacklisted_uuids=blacklist_uuids)
                elif attempt["prestart_rejected"]:
                    receipt["error_code"] = "prestart_rejected"
                    receipt["message"] = attempt["failover_reason"] or "pre-start GPU admission failed"
                else:
                    receipt["error_code"] = "command_failed"
                    receipt["message"] = f"command exited with code {attempt['exit_code']}"
                break
        except Exception as exc:
            receipt.update(
                state="failed",
                error_code=f"runner_error:{type(exc).__name__}",
                message=sanitize_line(str(exc), max_len=240),
            )
            with suppress(OSError):
                self._append_log(job_id, f"[rsi gpu run] fatal error: {exc}\n")
        finally:
            receipt["finished_at"] = _utc_iso(self.clock())
            receipt["ok"] = receipt["state"] == "succeeded" and bool(receipt["cleanup_verified"])
            if not receipt["ok"] and receipt["state"] == "succeeded":
                receipt["state"] = "failed"
                receipt["error_code"] = "cleanup_unverified"
            with suppress(OSError):
                self._write_receipt(receipt)
            with self.lock:
                self._active_jobs.discard(job_id)
                self._claimed_gpus.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                self._active_procs.pop(job_id, None)
                self._threads.pop(job_id, None)
            self._log_event(
                "GPU_JOB_DONE",
                f"job={job_id} state={receipt['state']} exit={receipt['exit_code']} "
                f"attempts={len(receipt['attempts'])} cleanup_verified={receipt['cleanup_verified']}",
            )
