"""Minimal Autonomous Outer Agent U (V3) for RSI Competition Profile.

Bypass entry alongside legacy `u_runner.py` (without mutating its 23-probe pipeline):
1. Reuses `director_native.run_native_turn` + `u_runner` RO mount expansion (no Docker) + checkout binding.
2. Controlled network & Host MCP channels (including Host-mediated `web_research` ToolPlugin) + `--offline`.
3. Standalone Git method workspace (`u-workspace/`) with ownership guard, shared `flock`, `git archive`, `base_main_sha` trials, `promote`/`rollback`, and soft reminders.
4. Full-identity `(run_mode, competition, round_id, evidence_rev)` versioned receipts, per-attempt evidence dirs, atomic publish, and directly-parseable `NEXT_ROUND_LAUNCH_SPEC.json` forcing `--post-round-u-mode off`.
5. Host-exclusive `delivery/` + fail-closed `staging/ -> delivery/` intake gate (ZIP/streaming blacklist + JSON/Parquet/CSV holdout overlap zero-tolerance + yellow-card licensing + boundary symlink checks).
6. V3.1: evolvable seed `METHOD.md` + immutable contract/trigger, `RESIDUAL_DIAGNOSIS.md` as the merged cross-round tree
   (per-rev `TREE_<rev>.md` snapshot, optional competition writeback), Host MCP on by default with recorded degradation,
   `host_delivery/` read-only next round, and admitted `next_baseline/` T0 switch with fallback.
"""
from __future__ import annotations

import csv, fcntl, hashlib, importlib, importlib.abc, importlib.machinery, importlib.util, io, json, math, os, re, shlex, shutil, subprocess, sys, tarfile, tempfile, time, uuid, zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

_KA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _KA_DIR.parents[1]
if str(_KA_DIR) not in sys.path:
    sys.path.insert(0, str(_KA_DIR))

GOAL_MAX_BYTES, MEMORY_MAX_BYTES = 2048, 15360
METHOD_SOFT_MAX_BYTES, TOOLS_SOFT_MAX_COUNT, TOOL_STALE_DAYS = 4096, 8, 30
RESIDUAL_DIAGNOSIS_SOFT_MAX_BYTES = 20480  # merged cross-round tree + round diagnosis: soft reminder only, never rejected
DEFAULT_TURN_TIMEOUT_SEC, DEFAULT_MAX_TURNS = 2700.0, 60
WEB_RESEARCH_TOOL_TIMEOUT_MS = 1_260_000  # >= plugin per-call window (960s wait + 240s reserve) plus margin
_RUNNABLE_SOURCE_EXTS = frozenset({".py", ".ipynb", ".sh", ".c", ".cpp", ".cc", ".cu", ".r", ".rs"})  # == competition_preflight src_exts
YELLOW_CARD_LICENSE_TAG = "needs_license_audit_before_final_award"
WORKSPACE_MARKER = ".outer_u_v3_workspace.json"
WEB_RESEARCH_PLUGIN_SPEC = "rsi_agent.tool_plugins.web_research:WebResearchToolPlugin"

DEFAULT_PUBLIC_HOSTS: tuple[str, ...] = (
    "www.kaggle.com", "kaggle.com", "github.com", "raw.githubusercontent.com", "api.github.com",
    "arxiv.org", "export.arxiv.org", "api.openalex.org", "huggingface.co", "pypi.org",
    "files.pythonhosted.org", "semanticscholar.org",
)
DEFAULT_WEB_RESEARCH_BIN = Path("/home/zengzhitao/.local/bin/web-research")
DEFAULT_WEB_RESEARCH_URL = "http://127.0.0.1:18795"
DEFAULT_WEB_RESEARCH_TOKEN_FILE = Path.home() / ".config/web-research-gateway/token"
DEFAULT_HOST_SOURCE = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
DEFAULT_HOST_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python")
DEFAULT_AGENT_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")
DEFAULT_CODEX_BIN = Path("/home/zengzhitao/.local/bin/codex")
DEFAULT_CLAUDE_BIN = Path("/usr/local/node-v20.20.2/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe")
PUBLIC_MCP_CAPS = ("web_search", "web_fetch", "paper_search", "deep_research", "kaggle_read", "public_sources", "public_asset")

_SHA256_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")
_TEXT_EXTS = frozenset({".py", ".ipynb", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".md", ".txt", ".csv", ".tsv", ".sh", ".cfg", ".ini", ".r", ".cpp", ".c", ".h"})
_TABULAR_EXTS = frozenset({".parquet", ".csv", ".tsv", ".jsonl"})
_OVERLAP_SCAN_MAX_BYTES = 32 * 1024 * 1024
_ID_COL_HINTS = ("id", "sample", "spectrum", "inchi", "smiles", "prompt", "fingerprint", "sha256", "key")
_TEXT_COL_HINTS = ("text", "passage", "content", "prompt", "response", "body", "question", "answer", "smiles", "inchi", "context", "doc", "title")
_PARQUET_COL_HINTS = tuple(dict.fromkeys((*_ID_COL_HINTS, *_TEXT_COL_HINTS)))
_UNVERIFIABLE_OVERLAP_REASONS = frozenset({
    "parquet_reader_unavailable",
    "parquet_parse_error",
    "parquet_overlap_scan_timeout",
    "tabular_parse_error",
    "tabular_asset_exceeds_overlap_scan_limit",
    "zero_overlap_scan_coverage",
    "unverifiable_tabular_asset",
})
_PARQUET_SUBPROC_SCRIPT = """
import hashlib, json, re, sys
path = sys.argv[1]
hints = tuple(json.loads(sys.argv[2]))
sha_re = re.compile(r"\\b[0-9a-fA-F]{64}\\b")
hex64_re = re.compile(r"[0-9a-f]{64}")

def norm(raw):
    txt = " ".join(str(raw or "").strip().lower().split())
    return txt if hex64_re.fullmatch(txt) else hashlib.sha256(txt.encode("utf-8")).hexdigest()

def collect(val, out):
    if val is None:
        return
    if isinstance(val, (bytes, bytearray)):
        s = val.decode("utf-8", errors="replace")
    else:
        s = str(val)
    if not s.strip():
        return
    for tok in sha_re.findall(s):
        out.add(tok.lower())
    out.add(norm(s))

fps = set()
pa = pq = None
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None

if pq is not None:
    try:
        tbl = pq.read_table(path)
        scanned = []
        for i, col in enumerate(tbl.column_names):
            ft = tbl.schema.field(i).type
            is_str = (
                pa.types.is_string(ft)
                or pa.types.is_large_string(ft)
                or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(ft))
                or (pa.types.is_dictionary(ft) and (pa.types.is_string(ft.value_type) or pa.types.is_large_string(ft.value_type)))
            )
            if is_str or any(h in col.lower() for h in hints):
                scanned.append(col)
                for v in tbl[col].to_pylist():
                    collect(v, fps)
        print(json.dumps({"ok": True, "reader": "pyarrow", "rows": tbl.num_rows, "cols_scanned": scanned, "fingerprints": sorted(fps)}))
        sys.exit(0)
    except Exception as exc:
        print(json.dumps({"ok": False, "reason": "parquet_parse_error", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}))
        sys.exit(1)

try:
    import pandas as pd
except ImportError:
    print(json.dumps({"ok": False, "reason": "parquet_reader_unavailable", "error": "neither pyarrow nor pandas available"}))
    sys.exit(2)

try:
    df = pd.read_parquet(path)
    scanned = []
    for col in df.columns:
        ser = df[col]
        is_str = bool(pd.api.types.is_string_dtype(ser) or ser.dtype == object)
        if is_str or any(h in str(col).lower() for h in hints):
            scanned.append(str(col))
            for v in ser.dropna().tolist():
                collect(v, fps)
    print(json.dumps({"ok": True, "reader": "pandas", "rows": len(df), "cols_scanned": scanned, "fingerprints": sorted(fps)}))
    sys.exit(0)
except ImportError as exc:
    print(json.dumps({"ok": False, "reason": "parquet_reader_unavailable", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}))
    sys.exit(2)
except Exception as exc:
    print(json.dumps({"ok": False, "reason": "parquet_parse_error", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}))
    sys.exit(1)
"""
_PERMISSIVE_LICENSES = frozenset({"mit", "apache-2.0", "apache 2.0", "apache2", "bsd", "bsd-2-clause", "bsd-3-clause", "isc", "cc0", "cc0-1.0", "cc-by-4.0", "cc by 4.0", "unlicense", "public domain", "mpl-2.0"})
_RESTRICTIVE_LICENSE_RE = re.compile(r"\b(?:cc[- ]?by[- ]?nc|nc-sa|non[- ]?commercial|gpl|agpl|proprietary|research[- ]?only|unknown|unspecified|custom)\b", re.I)
_TRUSTED_SPEC_CARRY_KEYS = (
    "agent_source", "host_source", "agent_python", "host_python", "host_env_file", "resource_registry",
    "gpu_host", "exclude_gpu_index", "gpu_pool_policy", "gpu_sched_state", "gpu_mib", "gpu_runtime_template",
    "hours", "max_executors", "reserve_final", "mid_cap", "model_name", "director_auth", "director_reasoning_effort",
    "standard_worker_model", "standard_worker_auth", "standard_reasoning_effort", "standard_max_output_tokens",
    "frontier_worker_model", "frontier_worker_auth", "frontier_reasoning_effort", "frontier_max_output_tokens",
    "fallback_model", "max_output_tokens", "no_auto_prior_art", "no_public_kernels_scout",
    "discussions_brief", "metric", "mode", "submission_filename", "t0_public_score", "t0_dev_score",
    "public_sota_score", "public_sota_ref", "target_sota", "startpoint_lineage_json", "deanchor_startpoint",
    "marginal_gain_key", "min_gap_closure_ratio", "require_sota_sources", "allow_binary_startpoint", "probe_imports",
    "forbidden_symlink_root", "score_command", "readonly_path", "anchor_readonly_path", "rule",
    "authorization_ref", "codex_bin", "codex_auth",
)
# Evolvable seed (u-workspace `METHOD.md`); hard limits, paths and channel state live only in the fixed contract below.
_STARTER_METHOD_MD = """\
# 外层 U 方法论（跨题通用；单题细节入 M/ 与 RESIDUAL_DIAGNOSIS.md）

## 定位与 KPI
两轮间纯 CPU 研究与备料，唯一 KPI 是帮下轮内层在真实 Public/Private LB 拿更高分（轮内排卡/融合/MID 归内层，不复述）。每动先问：能否改写下轮前 3 决定、多拿多少分？

## 1. 先验工程真伪，再谈归因
区分**最强可交版**与**最近候选**，晚到 LB 覆盖未定论判断。下算法结论前先排 4 类伪信号：
- **门禁误杀**：缺字段（如 `valid=true`）或格式偏差被拒，先小样例复现接纳链。
- **假平局/未激活**：断言无差前必核开关命中与运行日志，无日志禁判无效。
- **验证错配**：CPU/局部 `Δ=0` 只覆盖已测段，禁否定未跑的 GPU 读头，标「未验证」。
- **隐藏集暗坑**：预览过≠隐藏集过；核异常兜底、峰值与排队加运行时长余量。
公榜验整包，模块归因靠同口径配对。结论附证据 ID，无证标「假设」。

## 2. 差距三分与可挽回上限
差距拆为**工程失误**、**方法差**与 **CV–LB 噪声**；各线可挽回分注分母与假设，**多线合并必去重叠**，估不出写未知。按「可挽回分×把握÷GPU 成本与时钟」排序，`GOAL.md` 只写前 1–3 项。

## 3. 预算内自主调研
先查契约预置报告与只读输入，已覆盖即复用并核原件、禁重调层 3。缺口先用层 1/2 快查（`kaggle_read`、`web_search`/`web_fetch`、`paper_search`、`deep_research`）；仍有改写 `GOAL` 的分歧时，按契约剩余额度与时间自主调用 `web_research`：`chatgpt_pro` 快，`gemini_dr` 广度多引用，`chatgpt_dr` 最慢且占共享额度。一次问清约束与来源；外部数抽样核对，代码先过 CPU。

## 4. 纯 CPU 备料、换底包与防超时
- **先落底**：尽早写最小可用 `GOAL.md`/`M/INDEX.md`/`RESIDUAL_DIAGNOSIS.md` 防白卷，再迭代。
- **备料**：公开核、权重、清洗/回放/压测脚本进 `staging_dir`（CPU 冒烟过才标「已验证」，协议不明贴黄牌；能落成代码就不只写摘要）；确认更强且静态合规的新底包放 `staging_dir/next_baseline/`，Host 过检即换下轮 `baseline_dir`，不过检保原 T0。
- **分工**：`GOAL.md` 写 T0、1–3 主攻、判停与资产入口；`M/` 记本题增益、边界、回填表与协议；`RESIDUAL_DIAGNOSIS.md` 合载跨轮轨迹树（累计 `parent→child` DAG、关闭叶子与重开条件、冠军残差地图、晚到回填）与本轮诊断，超 20 KB 将早期已关闭轮次各压成 1 行。

## 5. 单轮自进化（`trial_method_dir`）
提炼出去掉题名/编号仍成立的跨题规则或通用 CPU 工具，且改前已用本轮轨迹或 CPU 小样例验真会改写决策，即可直接改本目录：有增必有删，旧条与闲置工具迁 `archive/`，`memory/changelog.md` 记一行（改法/证据/受益决策），由人工 `promote`；无跨题改进不硬改。严禁把赛题名、轮次、提交号/任务号或单题分数写进本文件。
"""
# Fixed system contract appended AFTER the evolvable METHOD.md (recency + precedence); rendered via `str.format`.
_CONTRACT_AND_TRIGGER_TEMPLATE = """\
## Contract & Trigger（系统固定契约，U 不可修改；与上方 METHOD.md 冲突时一律以本节为准）

### 本次触发与运行边界
- 触发身份：`{run_mode}/{competition}/{round_id}/{evidence_rev}`（第 `{attempt_num}` 次尝试）
- 算力与时长上限：`0 GPU`（纯 CPU 隔离沙盒），{budget_limit_display}
- 结构化收尾：结束时严格按系统 JSON Schema 输出 `OUTER_U_SUMMARY.json`（仅 `summary`、`actions`、`method_updated` 三个字段，`additionalProperties=false`；禁止改变 schema）
- 触发节奏：常态在全部晚到公榜出分或超时后单次运行；确需二次补分时以新 `evidence_rev` 重跑。本轮只写当前修订目录，既有证据与回执只读；下轮启动配置由 Host 自动生成并强制 `--post-round-u-mode off`

### 必交付交接件与上限（Fail-Closed，写完用 `wc -c` 自查）
1. `GOAL.md`：`{goal_path}` — 必填、非空、硬上限 `<= {goal_max_bytes} B`
2. `M/INDEX.md`：`{m_index_path}` — 必填；`{m_dir}` 下全部 `*.md` 递归合计严格 `< {m_total_max_bytes} B`
3. `RESIDUAL_DIAGNOSIS.md`：`{residual_diagnosis_path}` — 必填、非空；合载跨轮轨迹树（在上轮轨迹树上增量续写，不丢早期血缘）+ 本轮深度诊断；软上限约 `{residual_soft_kb} KB`（超量把早期已关闭轮次各压成 1 行，不硬拒）；挂载为下轮 `residual_diagnosis`，不计入 `M` 上限
4. 零符号链接：`handoff/`、`staging_dir`、`trial_method_dir` 内严禁出现任何 symlink（Host fail-closed 拒收）

### 资产备料与 Host 入库门禁（`staging_dir`）
- `staging_dir`：`{staging_dir}`（直接写入该路径，勿另建平级目录）
- 登记方式：在 `{staging_dir}/STAGING_MANIFEST.json` 的 `assets` 映射下以每项资产的顶层文件名或目录名为键（或以同级 `<asset_id>.meta.json` / `<asset_dir>/META.json`）登记非空 `source_url`、`license`、`fetched_at`（ISO-8601 UTC）。外部资产填上游原始 URL，协议未知填 `unspecified`；U 自制脚本以本次快照文件 URI 或 `self://` 登记内部来源与依据
- 放宽复用 + 双硬红线：允许直接复用 Kaggle 公开高分 Notebook、讨论区方案与开源权重。Host 从 `staging/` 入库至独占 `host_delivery/` 时仅硬拦两项：
  1. 命中本场明确黑名单：{forbid_patterns_display}（递归扫描文本、Notebook 与 ZIP 内部成员）；
  2. 命中验证集/留出集指纹重叠（零容忍）。留出集指纹由 Host 独占持有、在 `intake` 阶段自动核验，沙盒不可读；禁止在交接件中擅自写成 `unconfigured`
- 黄牌放行：协议不明或含非商用争议的资产探索期不拦截，由 Host 自动贴 `{yellow_card_tag}` 标签放行，留待最终主号选版前集中清账
- 下轮挂载：入库有资产时，Host 自动把 `host_delivery/` 挂入下轮 `NEXT_ROUND_LAUNCH_SPEC.json` 的 `readonly_path`
- 自动换底包：确认更强的新底包放 `{staging_dir}/next_baseline/`（目录，含 `kernel-metadata.json` 与非空可运行源码，同样登记来源）。Host 入库后做 `validate_type_c_bundle` 静态核验与源码检查（不跑旧 `score_command`），通过即切为下轮 `baseline_dir`，原 `baseline_dir` 留在下轮 `readonly_path` 兜底；未过检保留原 `baseline_dir` 并在回执记明原因，不影响本轮交接

### 安全与隔离红线
- 严禁访问、探测或操作 Kaggle 主号 `zhitaoz`、`~/.kaggle`、本地验证/留出集真值或指纹库、宿主机密钥与网关令牌（沙盒已物理隔离）；严禁发起任何 Kaggle 提交、启动内层轮次或留存后台常驻进程
- 与 `rsi-research`（18 题固定考场）严格单向离线隔离：仅消费 Host 明确挂载的只读输入，零代码耦合、零反向回流
- 仅可写入 `{handoff_dir}`、`{staging_dir}`、`{trial_method_dir}`；严禁在沙盒内执行 git 写操作或修改 `main`（试用分支提交由 Host 接管）

### 可用调研通道与实时状态
- 预置新鲜深度调研报告：{prefed_reports_display}（若非「无」，本轮严禁重复调用层 3 `web_research` 消耗每日配额）
- 层 3 `web_research` 今日剩余额度：{layer3_quota_display}（未知时按紧张处理；不设次数硬上限，整轮剩余不足 10 分钟时 Host 拦截慢 DR；超时或失败不自动重试）
- 本轮实际启用通道：
{research_channels_block}

### 自我进化工作区（`trial_method_dir`）
- 路径：`{trial_method_dir}`（验收通过后由 Host 提交至隔离分支 `{trial_branch}`，基线 `main@{base_main_sha}`，绝不覆盖 `main`，由人工 `promote`）
- 可编辑：`METHOD.md`、`tools/`、`memory/`、`archive/`（严禁修改或删除 `.outer_u_v3_workspace.json`）
- 软提醒（不阻断，供精简与 `promote` 审阅参考）：
{soft_reminders_block}

### 权威只读输入
- 证据快照：`{snapshot_path}`
- 上轮轨迹树：{prior_tree_path}
- 其他只读挂载：
{readonly_inputs_block}
"""


class _CheckoutPackageFinder(importlib.abc.MetaPathFinder):
    """Pin `rsi_agent` imports strictly to the active checkout instead of any editable main install."""

    def __init__(self, pkg_roots: dict[str, Path]):
        self.pkg_roots = pkg_roots

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        for pkg, root in self.pkg_roots.items():
            if fullname == pkg or fullname.startswith(pkg + "."):
                rel = fullname[len(pkg):].lstrip(".")
                base = root.joinpath(*rel.split(".")) if rel else root
                if base.is_dir():
                    init_py = base / "__init__.py"
                    if init_py.is_file():
                        return importlib.util.spec_from_file_location(fullname, init_py, submodule_search_locations=[str(base)])
                    spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
                    spec.submodule_search_locations = [str(base)]
                    return spec
                py_file = base.with_suffix(".py")
                if py_file.is_file():
                    return importlib.util.spec_from_file_location(fullname, py_file)
        return None


def _locate_rsi_skills_dir(root: Path) -> Path | None:
    cand = (root / "rsi-skills").resolve()
    if (cand / "__init__.py").is_file():
        return cand
    git_p = root / ".git"
    if git_p.is_file():
        try:
            txt = git_p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt.startswith("gitdir:"):
                gd = Path(txt.split(":", 1)[1].strip())
                if not gd.is_absolute():
                    gd = (root / gd).resolve()
                # Worktree gitdir is <common>/.git/worktrees/<name>
                common_parent = gd.parents[2] if gd.parent.name == "worktrees" else gd.parent
                alt = (common_parent / "rsi-skills").resolve()
                if (alt / "__init__.py").is_file():
                    return alt
        except (OSError, IndexError):
            pass
    return None


def ensure_checkout_import_binding(repo_root: Path | None = None, shim_parent: Path | None = None) -> Path | None:
    """Bind `rsi_agent` in-process (and via `.pythonpath-shim` for subprocesses) strictly to this checkout."""
    root = Path(repo_root or _REPO_ROOT).resolve()
    ka_dir = (root / "integrations" / "kaggle-auto").resolve()
    pkg_roots = {
        "rsi_agent": ka_dir,
        "rsi_agent.methods": (root / "skills").resolve(),
        "rsi_agent.memory": (root / "memory").resolve(),
    }
    rsi_skills_dir = _locate_rsi_skills_dir(root)
    if rsi_skills_dir is not None:
        pkg_roots["rsi_skills"] = rsi_skills_dir
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _CheckoutPackageFinder)]
    sys.meta_path.insert(0, _CheckoutPackageFinder(pkg_roots))
    if str(ka_dir) not in sys.path:
        sys.path.insert(0, str(ka_dir))
    existing = sys.modules.get("rsi_agent")
    if existing is not None:
        ef = getattr(existing, "__file__", None)
        if not ef or Path(ef).resolve().parent != ka_dir:
            for k in [name for name in list(sys.modules) if name == "rsi_agent" or name.startswith("rsi_agent.")]:
                del sys.modules[k]
    if shim_parent is None:
        return None
    shim_root = Path(shim_parent).resolve() / ".pythonpath-shim"
    shim_root.mkdir(parents=True, exist_ok=True)
    shim_links = [("rsi_agent", ka_dir)] + ([("rsi_skills", rsi_skills_dir)] if rsi_skills_dir else [])
    for name, target in shim_links:
        link = shim_root / name
        if link.is_symlink() or link.exists():
            if not (link.is_symlink() and link.resolve() == target):
                link.unlink()
                link.symlink_to(target, target_is_directory=True)
        else:
            link.symlink_to(target, target_is_directory=True)
    if str(shim_root) not in sys.path:
        sys.path.insert(0, str(shim_root))
    return shim_root


ensure_checkout_import_binding(_REPO_ROOT)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_token(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "").strip()).strip("-.") or "default"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _assert_no_symlinks_within(target: Path, boundary: Path, *, allow_missing: bool = False) -> Path:
    """Refuse symlink target, symlink ancestors inside boundary, nested symlinks, or boundary escape."""
    bound = boundary.resolve()
    raw = Path(target)
    if raw.is_symlink():
        raise ValueError(f"Symlink refused: {raw}")
    if not raw.exists():
        if allow_missing:
            return raw
        raise FileNotFoundError(f"Path not found: {raw}")
    cur = raw
    while True:
        if cur.is_symlink():
            raise ValueError(f"Symlink ancestor refused: {cur}")
        if cur == bound or cur.parent == cur:
            break
        cur = cur.parent
    res = raw.resolve()
    if res != bound and not res.is_relative_to(bound):
        raise ValueError(f"Path escapes boundary {bound}: {raw}")
    if res.is_dir():
        for dp, dns, fns in os.walk(res, followlinks=False):
            dp_p = Path(dp)
            for name in (*dns, *fns):
                if (dp_p / name).is_symlink():
                    raise ValueError(f"Nested symlink refused: {dp_p / name}")
    return res


def _copy_tree_no_symlinks(src: Path, dst: Path, *, skip_names: frozenset[str] = frozenset({".git"})) -> None:
    """Copy `src` -> `dst` refusing ANY symlink anywhere inside `src` (never dereferences symlinks)."""
    src_p = _assert_no_symlinks_within(src, src.parent)
    dst_p = Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    for c in list(dst_p.iterdir()):
        if c.name not in skip_names:
            shutil.rmtree(c) if c.is_dir() and not c.is_symlink() else c.unlink()
    for dp, dns, fns in os.walk(src_p, followlinks=False):
        dp_p = Path(dp)
        dns[:] = [d for d in sorted(dns) if d not in skip_names]
        rel_dir = dp_p.relative_to(src_p)
        out_dir = dst_p / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for d in dns:
            if (dp_p / d).is_symlink():
                raise ValueError(f"Symlink refused during copy: {dp_p / d}")
        for fn in sorted(fns):
            if fn in skip_names:
                continue
            sp = dp_p / fn
            if sp.is_symlink():
                raise ValueError(f"Symlink refused during copy: {sp}")
            shutil.copy2(sp, out_dir / fn)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    files = [path] if path.is_file() else [p for p in sorted(path.rglob("*")) if p.is_file() and not p.is_symlink()]
    for f in files:
        if path.is_dir():
            h.update(f.relative_to(path).as_posix().encode("utf-8") + b"\0")
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
    return h.hexdigest()


def _load_u_runner_ro_helpers() -> tuple[Callable[..., list[str]], Callable[[Path], list[Path]]]:
    ensure_checkout_import_binding(_REPO_ROOT)
    from rsi_agent.plugins import u_runner as ur  # type: ignore
    return ur._expand_non_ancestor_ro_paths, ur._collect_forbidden_ro_roots


def _is_private_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    return (not h) or h in ("localhost", "127.0.0.1", "::1") or h.endswith((".local", ".internal", ".rsi"))


# --- 2. Controlled Network & Host MCP Research Channels (incl. `web_research` ToolPlugin) ---
def build_research_channels(
    *, workspace: Path, offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = True, enable_web_research_mcp: bool = True, strict_host_mcp: bool = False,
    shim_root: Path | None = None, host_source: Path = DEFAULT_HOST_SOURCE,
    agent_python: Path = DEFAULT_AGENT_PYTHON, host_env_file: Path | None = None,
    web_research_bin: Path = DEFAULT_WEB_RESEARCH_BIN, web_research_url: str = DEFAULT_WEB_RESEARCH_URL,
    web_research_token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE, deadline_epoch: float | None = None,
) -> dict[str, Any]:
    if offline:
        return {"offline": True, "public_hosts": [], "web_search": "disabled", "mcp": {}, "services": [],
                "host_mcp": "offline", "mcp_degraded_reason": None, "web_research": False}
    raw = list(DEFAULT_PUBLIC_HOSTS) if public_hosts is None else list(public_hosts)
    hosts = list(dict.fromkeys(h.strip().lower() for h in raw if h and not _is_private_host(h)))
    mcp_cfg, services, eff_shim, degraded = {}, [], None, None
    if enable_host_mcp:
        try:
            ensure_checkout_import_binding(_REPO_ROOT)
            from rsi_agent.mcp_binding import prepare as prepare_mcp  # type: ignore
            eff_shim = shim_root or ensure_checkout_import_binding(_REPO_ROOT, Path(workspace).resolve().parent)
            caps = list(PUBLIC_MCP_CAPS)
            tool_plugins: list[str] = []
            if enable_web_research_mcp:
                tool_plugins.append(WEB_RESEARCH_PLUGIN_SPEC)
                caps.append("web_research")
            cfg: dict[str, Any] = {
                "mcp": {
                    "required": True, "tool_capabilities": caps, "tool_plugins": tool_plugins,
                    "binding": {"gpu_mib": 0},
                    "research_service_python": str(agent_python),
                    "research_service_pythonpath": str(eff_shim),
                    "web_research_bin": str(web_research_bin),
                    "web_research_url": str(web_research_url),
                    "web_research_token_file": str(web_research_token_file),
                    # Codex must outwait one blocking `web_research` call so the Host's structured timeout reaches U.
                    **({"tool_timeout_ms": WEB_RESEARCH_TOOL_TIMEOUT_MS} if enable_web_research_mcp else {}),
                    **({"host_environment_file": str(host_env_file.resolve())} if host_env_file else {}),
                },
                "native": {"python": str(agent_python)},
            }
            prepared = prepare_mcp(workspace, cfg, float(deadline_epoch or (time.time() + DEFAULT_TURN_TIMEOUT_SEC)), str(host_source))
            mcp_cfg, services = prepared.get("mcp") or {}, prepared.get("services") or []
        except Exception as exc:  # noqa: BLE001 - degrade to native allow-listed search unless strict
            if strict_host_mcp:
                raise
            mcp_cfg, services, eff_shim = {}, [], None
            degraded = f"{type(exc).__name__}: {str(exc)[:160]}"
    host_mcp = "disabled" if not enable_host_mcp else ("degraded" if degraded else "enabled")
    return {"offline": False, "public_hosts": hosts, "web_search": "live" if hosts else "disabled",
            "mcp": mcp_cfg, "services": services, "shim_root": str(eff_shim) if eff_shim else None,
            "host_mcp": host_mcp, "mcp_degraded_reason": degraded,
            "web_research": host_mcp == "enabled" and enable_web_research_mcp}


_PREFED_REPORT_NAME_RE = re.compile(r"(?:^dr[-_.]|deep[-_ ]?research|web[-_ ]?research|external[-_ ]?research|chatgpt|gemini|调研)", re.I)
LAYER3_QUOTA_UNKNOWN = "unknown (probe unavailable)"


def _detect_prefed_reports(readonly_paths: Iterable[str | Path] | None, *, max_items: int = 12) -> str:
    """Deep/external research `.md` reports among explicit read-only inputs (a file, or a dir up to depth 2)."""
    found: list[str] = []
    for raw in readonly_paths or []:
        try:
            p = Path(raw)
            if p.is_symlink():
                continue
            root = p.resolve()
            if root.is_file():
                cands = [root]
            elif root.is_dir():
                cands = [c for c in (*sorted(root.glob("*.md")), *sorted(root.glob("*/*.md")))
                         if not c.is_symlink() and not c.parent.is_symlink() and c.resolve().is_relative_to(root)]
            else:
                continue
            found.extend(str(c.resolve()) for c in cands
                         if c.suffix.lower() == ".md" and c.is_file() and _PREFED_REPORT_NAME_RE.search(c.name))
        except OSError:
            continue
    uniq = list(dict.fromkeys(found))
    if not uniq:
        return "无"
    return "、".join(f"`{x}`" for x in uniq[:max_items]) + (f" 等共 {len(uniq)} 份" if len(uniq) > max_items else "")


def _quota_display(label: str, entry: Any, default_limit: int) -> str | None:
    def _num(v: Any) -> int | None:
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    if isinstance(entry, dict):
        limit = next((n for k in ("limit", "max", "quota", "daily_limit", "cap") if (n := _num(entry.get(k))) is not None), None)
        used = next((n for k in ("used", "count", "consumed") if (n := _num(entry.get(k))) is not None), None)
        remaining = _num(entry.get("remaining"))
    else:
        limit, used, remaining = None, _num(entry), None  # a bare number under `daily_usage` counts today's usage
    limit = default_limit if limit is None else limit
    if remaining is None and used is not None:
        remaining = max(0, limit - used)
    return None if remaining is None else f"{label} 剩余 {remaining}/{limit}"


def _probe_web_research_quota(
    *, web_research_bin: Path = DEFAULT_WEB_RESEARCH_BIN, web_research_url: str = DEFAULT_WEB_RESEARCH_URL,
    web_research_token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE, offline: bool = False, timeout: float = 5.0,
) -> str:
    """Host-side read-only `web-research status` probe for the contract: never starts a job, never raises."""
    if offline:
        return "不可用（--offline）"
    try:
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("KAGGLE_")}
        proc = subprocess.run(
            [str(web_research_bin), "--url", str(web_research_url), "--token-file", str(web_research_token_file), "status"],
            env=env, capture_output=True, text=True, timeout=timeout, check=False,
        )
        if proc.returncode != 0:
            return LAYER3_QUOTA_UNKNOWN
        tok_p = Path(web_research_token_file)
        tok = tok_p.read_text(encoding="utf-8", errors="ignore").strip() if tok_p.is_file() else ""
        out = proc.stdout.replace(tok, "[REDACTED_TOKEN]") if len(tok) >= 6 else proc.stdout
        usage = json.loads(out).get("daily_usage")
    except Exception:  # noqa: BLE001 - advisory probe only; schema of `daily_usage` is not pinned
        return LAYER3_QUOTA_UNKNOWN
    if not isinstance(usage, dict):
        return LAYER3_QUOTA_UNKNOWN
    parts = [(lbl, _quota_display(lbl, usage.get(key), cap)) for lbl, key, cap in (("ChatGPT", "chatgpt", 10), ("Gemini", "gemini", 20))]
    if not any(txt for _, txt in parts):
        return LAYER3_QUOTA_UNKNOWN
    return "；".join(txt or f"{lbl} 未知" for lbl, txt in parts)


def _research_channels_block(ch: dict[str, Any]) -> str:
    if ch.get("offline"):
        return "  - `--offline`：外网、Host MCP 与层 3 `web_research` 全部关闭，仅用只读输入与纯 CPU 推理"
    hosts = list(ch.get("public_hosts") or [])
    host_txt = f"（白名单 {len(hosts)} 个域名：{', '.join(hosts[:6])}{' 等' if len(hosts) > 6 else ''}）" if hosts else "（无白名单域名）"
    lines = [f"  - 原生 `web_search`：{ch.get('web_search')}{host_txt}"]
    if ch.get("host_mcp") == "enabled":
        lines.append("  - Host MCP 层 1/2：已启用（" + "/".join(f"`{c}`" for c in PUBLIC_MCP_CAPS) + "）")
    elif ch.get("host_mcp") == "degraded":
        lines.append(f"  - Host MCP：绑定失败已降级（{ch.get('mcp_degraded_reason')}），本轮仅保留原生白名单检索，勿反复重试")
    else:
        lines.append("  - Host MCP：本轮按 `--no-host-mcp` 显式关闭，仅保留原生白名单检索")
    lines.append("  - 层 3 `web_research`：" + ("已启用（Host 代调，令牌不入沙盒）" if ch.get("web_research") else "未启用"))
    return "\n".join(lines)


def _render_contract_and_trigger(
    *, run_mode: str, competition: str, round_id: str, evidence_rev: str, attempt_num: int,
    max_turns: int, timeout_seconds: float, deadline_epoch: float,
    handoff_dir: Path, staging_dir: Path, trial_dir: Path, trial_branch: str, base_main_sha: str,
    forbid_patterns: Iterable[str], channels: dict[str, Any], layer3_quota: str, prefed_reports: str,
    soft_reminders: Iterable[str], snapshot_path: Path, prior_tree: Path | None, readonly_inputs: Iterable[str | Path],
    executor: str = "codex",
) -> str:
    """Immutable contract appended after METHOD.md; every template placeholder must be supplied."""
    forbids = [str(p) for p in forbid_patterns if str(p)]
    time_budget_min = max(1, round(float(timeout_seconds) / 60.0))
    deadline_utc = datetime.fromtimestamp(float(deadline_epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if str(executor or "").strip().lower() == "codex":
        budget_limit_display = (
            f"本轮由宿主机墙钟限时 `{time_budget_min}` 分钟"
            f"（配置上限字段 `{int(max_turns)}` 仅作 claude 通道对齐参考），截止 `{deadline_utc}`"
        )
    else:
        budget_limit_display = f"上限 `{int(max_turns)}` turns / `{time_budget_min}` 分钟，截止 `{deadline_utc}`"
    return _CONTRACT_AND_TRIGGER_TEMPLATE.format(
        run_mode=run_mode, competition=competition, round_id=round_id, evidence_rev=evidence_rev, attempt_num=attempt_num,
        budget_limit_display=budget_limit_display,
        goal_path=handoff_dir / "GOAL.md", goal_max_bytes=GOAL_MAX_BYTES,
        m_index_path=handoff_dir / "M" / "INDEX.md", m_dir=handoff_dir / "M", m_total_max_bytes=MEMORY_MAX_BYTES,
        residual_diagnosis_path=handoff_dir / "RESIDUAL_DIAGNOSIS.md", residual_soft_kb=RESIDUAL_DIAGNOSIS_SOFT_MAX_BYTES // 1024,
        staging_dir=staging_dir, forbid_patterns_display="、".join(f"`{p}`" for p in forbids) or "无（本场未配置）",
        yellow_card_tag=YELLOW_CARD_LICENSE_TAG, handoff_dir=handoff_dir, trial_method_dir=trial_dir,
        trial_branch=trial_branch, base_main_sha=base_main_sha[:12],
        prefed_reports_display=prefed_reports, layer3_quota_display=layer3_quota,
        research_channels_block=_research_channels_block(channels),
        soft_reminders_block="\n".join(f"  - {r}" for r in soft_reminders) or "  - 无",
        snapshot_path=snapshot_path,
        prior_tree_path=(f"`{Path(prior_tree).resolve()}`（只读；本轮在其上增量续写 `RESIDUAL_DIAGNOSIS.md`）"
                         if prior_tree else "无（首轮或未提供；本轮起新建轨迹树）"),
        readonly_inputs_block="\n".join(f"  - `{Path(p).resolve()}`" for p in readonly_inputs) or "  - 无",
    )


# --- 3. Independent Git Method Workspace (`u-workspace/`) ---
class UWorkspace:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _git(self, *args: str, cwd: Path | None = None, check: bool = True) -> str:
        proc = subprocess.run(["git", "-C", str(cwd or self.root), *args], capture_output=True, text=True, check=False)
        if check and proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc.stdout.strip()

    @staticmethod
    def branch_name(competition: str, round_id: str, evidence_rev: str) -> str:
        return f"trial/{_safe_token(competition)}-{_safe_token(round_id)}-{_safe_token(evidence_rev)}"

    @contextmanager
    def _lock(self):
        lock_p = (self.root / ".git" / "outer_u_workspace.lock") if (self.root / ".git").is_dir() else (self.root.parent / f".{self.root.name}.outer_u_ws.lock")
        lock_p.parent.mkdir(parents=True, exist_ok=True)
        with lock_p.open("a", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            yield

    def _assert_owned(self, *, allow_new: bool = False) -> None:
        marker_p = self.root / WORKSPACE_MARKER
        has_git = (self.root / ".git").exists()
        if marker_p.is_file():
            doc = _read_json(marker_p)
            if isinstance(doc, dict) and doc.get("managed_by") == "outer_u_v3":
                return
            raise ValueError(f"Invalid outer_u_v3 workspace marker: {marker_p}")
        if not allow_new:
            raise ValueError(f"Refusing operation on non-outer_u_v3 workspace (missing {WORKSPACE_MARKER}): {self.root}")
        if has_git:
            raise ValueError(f"Refusing to adopt existing non-U Git repository as u-workspace: {self.root}")
        if self.root.exists() and any(self.root.iterdir()):
            raise ValueError(f"Refusing to initialize u-workspace in non-empty unmanaged directory: {self.root}")

    def _assert_clean_worktree(self) -> None:
        if self._git("status", "--porcelain"):
            raise ValueError(f"Refusing promote/rollback on dirty u-workspace (uncommitted changes present): {self.root}")

    def init(self) -> dict[str, Any]:
        with self._lock():
            self._assert_owned(allow_new=True)
            self.root.mkdir(parents=True, exist_ok=True)
            if not (self.root / ".git").exists():
                self._git("init", "-b", "main")
            marker_p = self.root / WORKSPACE_MARKER
            if not marker_p.exists():
                _write_json_atomic(marker_p, {"schema_version": 1, "managed_by": "outer_u_v3", "created_utc": _utc_now()})
            for sub in ("tools", "memory", "archive"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
                (self.root / sub / ".gitkeep").touch(exist_ok=True)
            if not (self.root / "METHOD.md").exists():
                (self.root / "METHOD.md").write_text(_STARTER_METHOD_MD, encoding="utf-8")
            if not self._git("rev-parse", "--verify", "HEAD", check=False):
                self._git("add", "-A")
                self._git("-c", "user.name=outer-u", "-c", "user.email=outer-u@local", "commit", "-m", "init u-workspace")
        return self.status()

    def collect_soft_reminders(
        self, target_dir: Path | None = None, competition: str = "", round_id: str = "", base_ref: str | None = None,
    ) -> list[str]:
        base = Path(target_dir or self.root)
        reminders: list[str] = []
        mp = base / "METHOD.md"
        mtxt = mp.read_text(encoding="utf-8", errors="replace") if mp.is_file() else ""
        if len(mtxt.encode("utf-8")) > METHOD_SOFT_MAX_BYTES:
            reminders.append(f"METHOD.md is {len(mtxt.encode('utf-8'))} B (>{METHOD_SOFT_MAX_BYTES} B soft target); consider pruning to archive/.")
        tdir = base / "tools"
        tools = sorted(p for p in tdir.iterdir() if p.is_file() and not p.name.startswith(".")) if tdir.is_dir() else []
        if len(tools) > TOOLS_SOFT_MAX_COUNT:
            reminders.append(f"tools/ has {len(tools)} scripts (>{TOOLS_SOFT_MAX_COUNT} soft target); consider archiving unused tools.")
        now = time.time()
        for t in tools:
            age_d = (now - t.stat().st_mtime) / 86400.0
            if age_d > TOOL_STALE_DAYS and t.name not in mtxt:
                reminders.append(f"tools/{t.name} is unreferenced in METHOD.md and untouched for {int(age_d)}d.")
        hits = self._method_pollution_hits(mtxt, competition, round_id, base_ref)
        if hits:
            reminders.append(
                f"METHOD.md adds {len(hits)} line(s) naming this competition/round or an 8+ digit ID "
                f"(e.g. {hits[0][:80]!r}); move single-competition facts to M/ or RESIDUAL_DIAGNOSIS.md before promote."
            )
        return reminders

    def _method_pollution_hits(self, mtxt: str, competition: str, round_id: str, base_ref: str | None) -> list[str]:
        """Read-only diff vs `base_ref` (or HEAD): added METHOD.md lines naming the competition, round, or long IDs."""
        if not mtxt.strip():
            return []
        old = self._git("show", f"{base_ref or 'HEAD'}:METHOD.md", check=False) if (self.root / ".git").exists() else ""
        old_lines = {ln.strip() for ln in old.splitlines()}
        pats = [re.compile(r"\b\d{8,}\b", re.ASCII)]
        for tok in (competition, round_id):
            parts = [x for x in re.split(r"[-_\s]+", str(tok or "").strip()) if x]
            if sum(len(x) for x in parts) >= 4:  # very short tokens (e.g. `r1`) would flag ordinary prose
                pats.append(re.compile(r"(?<![0-9A-Za-z])" + r"[-_\s]+".join(map(re.escape, parts)) + r"(?![0-9A-Za-z])", re.I))
        return [ln.strip() for ln in mtxt.splitlines()
                if ln.strip() and ln.strip() not in old_lines and any(p.search(ln) for p in pats)]

    def export_main_snapshot(self, target_dir: Path) -> str:
        """Export committed `main` via `git archive` under lock (never copies dirty working tree)."""
        self.init()
        with self._lock():
            self._assert_owned()
            base_sha = self._git("rev-parse", "main")
            dst = Path(target_dir).resolve()
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(["git", "-C", str(self.root), "archive", "--format=tar", base_sha], capture_output=True, check=True)
            with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
                for m in tf.getmembers():
                    if m.issym() or m.islnk() or Path(m.name).is_absolute() or ".." in Path(m.name).parts:
                        raise ValueError(f"Unsafe archive member in u-workspace main: {m.name}")
                    out = dst / m.name
                    if m.isdir():
                        out.mkdir(parents=True, exist_ok=True)
                    elif m.isfile():
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(m) as src_f:  # type: ignore[union-attr]
                            out.write_bytes(src_f.read())
            return base_sha

    def sync_and_commit_trial(
        self, competition: str, round_id: str, evidence_rev: str, edited_dir: Path, message: str,
        *, base_main_sha: str | None = None,
    ) -> dict[str, Any]:
        self.init()
        with self._lock():
            self._assert_owned()
            branch = self.branch_name(competition, round_id, evidence_rev)
            start_ref = base_main_sha or self._git("rev-parse", "main")
            wt = self.root / ".git" / f"outer-u-wt-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            exists = bool(self._git("rev-parse", "--verify", f"refs/heads/{branch}", check=False))
            self._git("worktree", "add", *([str(wt), branch] if exists else ["-b", branch, str(wt), start_ref]))
            try:
                _copy_tree_no_symlinks(Path(edited_dir), wt, skip_names=frozenset({".git", WORKSPACE_MARKER}))
                if not (wt / WORKSPACE_MARKER).exists():
                    shutil.copy2(self.root / WORKSPACE_MARKER, wt / WORKSPACE_MARKER)
                reminders, committed = self.collect_soft_reminders(wt, competition, round_id, base_ref=start_ref), False
                if self._git("status", "--porcelain", cwd=wt):
                    self._git("add", "-A", cwd=wt)
                    self._git("-c", "user.name=outer-u", "-c", "user.email=outer-u@local", "commit", "-m", message, cwd=wt)
                    committed = True
                return {"branch": branch, "base_main_sha": start_ref, "committed": committed,
                        "commit_sha": self._git("rev-parse", "HEAD", cwd=wt),
                        "main_sha": self._git("rev-parse", "main"), "soft_reminders": reminders}
            finally:
                self._git("worktree", "remove", "--force", str(wt), check=False)
                shutil.rmtree(wt, ignore_errors=True)

    def promote(self, branch: str) -> dict[str, Any]:
        with self._lock():
            self._assert_owned()
            self._assert_clean_worktree()
            if not branch.startswith("trial/") or not self._git("rev-parse", "--verify", f"refs/heads/{branch}", check=False):
                raise ValueError(f"Invalid or missing trial branch: {branch}")
            prev_main = self._git("rev-parse", "main")
            self._git("checkout", "main")
            self._git("-c", "user.name=outer-u", "-c", "user.email=outer-u@local", "merge", "--no-ff", branch, "-m", f"promote {branch}")
            new_main = self._git("rev-parse", "main")
            with (self.root / ".git" / "outer_u_promotions.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": _utc_now(), "action": "promote", "branch": branch, "prev_main": prev_main, "new_main": new_main}) + "\n")
            return {"status": "promoted", "branch": branch, "previous_main": prev_main, "new_main": new_main,
                    "soft_reminders": self.collect_soft_reminders()}

    def rollback(self, steps: int = 1) -> dict[str, Any]:
        with self._lock():
            self._assert_owned()
            self._assert_clean_worktree()
            if steps < 1:
                raise ValueError("steps must be >= 1")
            cur_main = self._git("rev-parse", "main")
            log_p = self.root / ".git" / "outer_u_promotions.jsonl"
            stack: list[str] = []
            if log_p.is_file():
                for ln in log_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    ev = json.loads(ln)
                    if ev.get("action") == "promote" and ev.get("prev_main"):
                        stack.append(ev["prev_main"])
                    elif ev.get("action") == "rollback":
                        for _ in range(int(ev.get("steps") or 1)):
                            if stack:
                                stack.pop()
            if len(stack) < steps:
                raise ValueError(f"Cannot rollback {steps} step(s): only {len(stack)} recorded outer_u_v3 promotion(s)")
            target = stack[-steps]
            self._git("checkout", "main")
            self._git("reset", "--hard", target)
            with log_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": _utc_now(), "action": "rollback", "steps": steps, "prev_main": cur_main, "restored_main": target}) + "\n")
            return {"status": "rolled_back", "previous_main": cur_main, "restored_main": target}

    def status(self) -> dict[str, Any]:
        self._assert_owned()
        branches = [b.strip().lstrip("* ") for b in self._git("branch", "--list", "trial/*", check=False).splitlines() if b.strip()]
        mp = self.root / "METHOD.md"
        return {"root": str(self.root), "main_sha": self._git("rev-parse", "main", check=False),
                "trial_branches": branches, "method_bytes": mp.stat().st_size if mp.is_file() else 0,
                "soft_reminders": self.collect_soft_reminders()}


# --- 5. Fail-Closed `staging/` -> Host `delivery/` Intake Gate ---
def normalize_fingerprint(raw: str) -> str:
    txt = " ".join(str(raw or "").strip().lower().split())
    return txt if re.fullmatch(r"[0-9a-f]{64}", txt) else hashlib.sha256(txt.encode("utf-8")).hexdigest()


def load_holdout_fingerprints(source: Path | Iterable[str] | None) -> tuple[set[str], bool]:
    """Fail-closed holdout loader: returns `(fp_set, configured)`. Missing/empty file raises."""
    if source is None:
        return set(), False
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"Configured holdout fingerprints file not found: {p}")
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            raise ValueError(f"Configured holdout fingerprints file is empty: {p}")
        if p.suffix.lower() == ".json":
            doc = json.loads(raw)
            items = doc.get("fingerprints", []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
            fps = {normalize_fingerprint(str(x)) for x in items if str(x).strip()}
        else:
            fps = {normalize_fingerprint(ln) for ln in raw.splitlines() if ln.strip()}
        if not fps:
            raise ValueError(f"Configured holdout fingerprints file yielded zero fingerprints: {p}")
        return fps, True
    fps = {normalize_fingerprint(str(x)) for x in source if str(x).strip()}
    if not fps:
        raise ValueError("Configured holdout_fingerprints iterable is empty")
    return fps, True


def _extract_json_value_fps(obj: Any, fps: set[str], *, parent_key: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            if isinstance(v, (str, int)) and any(h in ks for h in _PARQUET_COL_HINTS) and str(v).strip():
                _collect_cell_fps(v, fps)
            else:
                _extract_json_value_fps(v, fps, parent_key=ks)
    elif isinstance(obj, list):
        is_id_list = any(h in parent_key for h in _PARQUET_COL_HINTS)
        for item in obj:
            if isinstance(item, (str, int)) and is_id_list and str(item).strip():
                _collect_cell_fps(item, fps)
            elif isinstance(item, (dict, list)):
                _extract_json_value_fps(item, fps, parent_key=parent_key)


def _collect_cell_fps(val: Any, fps: set[str]) -> None:
    if val is None:
        return
    s = val.decode("utf-8", errors="replace") if isinstance(val, (bytes, bytearray)) else str(val)
    if not s.strip():
        return
    fps.update(tok.lower() for tok in _SHA256_RE.findall(s))
    fps.add(normalize_fingerprint(s))


def _extract_parquet_fps_inprocess(data: bytes, fps: set[str]) -> tuple[bool, str | None]:
    """Try in-process pyarrow/pandas Parquet scan. Returns `(handled, error_reason)`."""
    pa = pq = None
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        pa = pq = None
    if pq is not None and pa is not None:
        try:
            tbl = pq.read_table(io.BytesIO(data))
            for i, col in enumerate(tbl.column_names):
                ft = tbl.schema.field(i).type
                is_str = (
                    pa.types.is_string(ft)
                    or pa.types.is_large_string(ft)
                    or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(ft))
                    or (pa.types.is_dictionary(ft) and (pa.types.is_string(ft.value_type) or pa.types.is_large_string(ft.value_type)))
                )
                if is_str or any(h in col.lower() for h in _PARQUET_COL_HINTS):
                    for v in tbl[col].to_pylist():
                        _collect_cell_fps(v, fps)
            return True, None
        except Exception:
            return True, "parquet_parse_error"
    try:
        import pandas as pd  # type: ignore
    except ImportError:
        return False, None
    try:
        df = pd.read_parquet(io.BytesIO(data))
        for col in df.columns:
            ser = df[col]
            is_str = bool(pd.api.types.is_string_dtype(ser) or ser.dtype == object)
            if is_str or any(h in str(col).lower() for h in _PARQUET_COL_HINTS):
                for v in ser.dropna().tolist():
                    _collect_cell_fps(v, fps)
        return True, None
    except ImportError:
        return False, None
    except Exception:
        return True, "parquet_parse_error"


def _extract_parquet_fps_via_host_python(
    data: bytes, host_python: Path | None, *, timeout: float = 30.0
) -> tuple[set[str], list[str]]:
    """Bounded subprocess fallback to `host_python` when current interpreter lacks pyarrow/pandas."""
    if host_python is None:
        return set(), ["parquet_reader_unavailable"]
    hp = Path(host_python)
    if not hp.is_file() or not os.access(hp, os.X_OK):
        return set(), ["parquet_reader_unavailable"]
    with tempfile.TemporaryDirectory(prefix="outer_u_pq_") as td:
        pq_path = Path(td) / "asset.parquet"
        pq_path.write_bytes(data)
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("KAGGLE_")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                [str(hp), "-B", "-c", _PARQUET_SUBPROC_SCRIPT, str(pq_path), json.dumps(list(_PARQUET_COL_HINTS))],
                env=env, capture_output=True, text=True, timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            return set(), ["parquet_overlap_scan_timeout"]
        except OSError:
            return set(), ["parquet_reader_unavailable"]
    try:
        doc = json.loads((proc.stdout or "").strip())
    except ValueError:
        return set(), ["parquet_parse_error"]
    if proc.returncode == 0 and isinstance(doc, dict) and doc.get("ok") is True:
        return {str(x) for x in (doc.get("fingerprints") or []) if str(x).strip()}, []
    reason = str(doc.get("reason") or "parquet_parse_error") if isinstance(doc, dict) else "parquet_parse_error"
    return set(), [reason if reason in _UNVERIFIABLE_OVERLAP_REASONS else "parquet_parse_error"]


def _extract_fps_from_bytes(
    name: str, data: bytes, fps: set[str], *, host_python: Path | None = DEFAULT_HOST_PYTHON
) -> list[str]:
    ext = Path(name).suffix.lower()
    if ext == ".parquet":
        handled, err = _extract_parquet_fps_inprocess(data, fps)
        if handled:
            return [err] if err else []
        sub_fps, errs = _extract_parquet_fps_via_host_python(data, host_python)
        fps.update(sub_fps)
        return errs
    if ext not in _TEXT_EXTS:
        return []
    txt = data.decode("utf-8", errors="replace")
    fps.update(tok.lower() for tok in _SHA256_RE.findall(txt))
    if ext in (".csv", ".tsv"):
        try:
            rows = list(csv.reader(txt.splitlines(), delimiter="\t" if ext == ".tsv" else ","))
        except csv.Error:
            return ["tabular_parse_error"]
        if rows:
            scan_cols = [i for i, col in enumerate(c.strip().lower() for c in rows[0]) if any(h in col for h in _PARQUET_COL_HINTS)]
            for r in rows[1:]:
                if any(c.strip() for c in r):
                    fps.add(normalize_fingerprint(",".join(c.strip() for c in r)))
                    for i in scan_cols:
                        if i < len(r) and r[i].strip():
                            _collect_cell_fps(r[i], fps)
    elif ext == ".json":
        try:
            _extract_json_value_fps(json.loads(txt), fps)
        except ValueError:
            pass
    elif ext == ".jsonl":
        for ln in txt.splitlines():
            if ln.strip():
                fps.add(normalize_fingerprint(ln))
                try:
                    _extract_json_value_fps(json.loads(ln), fps)
                except ValueError:
                    pass
    elif ext == ".txt" and any(h in Path(name).name.lower() for h in ("sample", "id", "fingerprint", "split", "val", "dev")):
        fps.update(normalize_fingerprint(ln) for ln in txt.splitlines() if ln.strip())
    return []


def _stream_scan_forbid(fh: io.BufferedIOBase | Any, patterns: list[tuple[str, re.Pattern[str]]], where: str) -> list[dict[str, str]]:
    """Stream-scan arbitrarily large text/notebook/ZIP members in 512 KiB overlapping chunks (no 4 MiB bypass)."""
    hits: list[dict[str, str]] = []
    matched: set[str] = set()
    tail = ""
    while True:
        chunk = fh.read(512 * 1024)
        if not chunk:
            break
        text = tail + (chunk.decode("utf-8", errors="replace") if isinstance(chunk, (bytes, bytearray)) else str(chunk))
        for raw_pat, rx in patterns:
            if raw_pat not in matched and rx.search(text):
                matched.add(raw_pat)
                hits.append({"pattern": raw_pat, "where": where})
        if len(matched) == len(patterns):
            break
        tail = text[-4096:]
    return hits


def _scan_asset_forbid_and_fps(
    entry: Path, meta: dict[str, Any], patterns: list[tuple[str, re.Pattern[str]]], collect_fps: bool,
    *, host_python: Path | None = DEFAULT_HOST_PYTHON,
) -> tuple[list[dict[str, str]], set[str], list[str], bool]:
    forbid_hits: list[dict[str, str]] = []
    extra_reasons: list[str] = []
    fps: set[str] = set()
    has_tabular = False
    if collect_fps:
        fps.update(normalize_fingerprint(str(v)) for k in ("sample_fingerprints", "sample_ids", "fingerprints")
                   for v in (meta.get(k) if isinstance(meta.get(k), list) else []) if str(v).strip())
    meta_blob = json.dumps(meta, ensure_ascii=False)
    for raw_pat, rx in patterns:
        if rx.search(entry.name) or rx.search(meta_blob):
            forbid_hits.append({"pattern": raw_pat, "where": "metadata_or_name"})

    def _scan_member_fps(member_name: str, member_ext: str, size: int, read_bytes_fn: Callable[[], bytes]) -> None:
        nonlocal has_tabular
        is_tab = member_ext in _TABULAR_EXTS
        if is_tab:
            has_tabular = True
        if not collect_fps or not (member_ext in _TEXT_EXTS or member_ext == ".parquet"):
            return
        if size > _OVERLAP_SCAN_MAX_BYTES:
            if is_tab:
                extra_reasons.append("tabular_asset_exceeds_overlap_scan_limit")
            return
        if is_tab:
            file_fps: set[str] = set()
            errs = _extract_fps_from_bytes(member_name, read_bytes_fn(), file_fps, host_python=host_python)
            extra_reasons.extend(errs)
            if not file_fps and not errs:
                extra_reasons.append("zero_overlap_scan_coverage")
            fps.update(file_fps)
        else:
            extra_reasons.extend(_extract_fps_from_bytes(member_name, read_bytes_fn(), fps, host_python=host_python))

    scan_files = [entry] if entry.is_file() else [p for p in sorted(entry.rglob("*")) if p.is_file()]
    for f in scan_files:
        rel = f.name if entry.is_file() else f.relative_to(entry).as_posix()
        for raw_pat, rx in patterns:
            if rx.search(rel):
                forbid_hits.append({"pattern": raw_pat, "where": rel})
        ext = f.suffix.lower()
        if ext == ".zip":
            try:
                with zipfile.ZipFile(f, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        mname = info.filename.lstrip("./")
                        if Path(mname).is_absolute() or ".." in Path(mname).parts:
                            extra_reasons.append("unsafe_zip_member")
                            continue
                        mwhere = f"{rel}!/{mname}"
                        for raw_pat, rx in patterns:
                            if rx.search(mname):
                                forbid_hits.append({"pattern": raw_pat, "where": mwhere})
                        mext = Path(mname).suffix.lower()
                        if mext in _TEXT_EXTS and patterns:
                            with zf.open(info, "r") as zfh:
                                forbid_hits.extend(_stream_scan_forbid(zfh, patterns, mwhere))
                        _scan_member_fps(mname, mext, info.file_size, lambda _zf=zf, _info=info: _zf.read(_info))
            except zipfile.BadZipFile:
                extra_reasons.append("corrupt_zip_archive")
            continue
        if ext in _TEXT_EXTS and patterns:
            with f.open("rb") as fh:
                forbid_hits.extend(_stream_scan_forbid(fh, patterns, rel))
        _scan_member_fps(f.name, ext, f.stat().st_size, f.read_bytes)
    return forbid_hits, fps, extra_reasons, has_tabular


def _detect_license(asset: Path, meta: dict[str, Any]) -> tuple[str, bool]:
    declared = str(meta.get("license") or "").strip()
    if not declared and asset.is_dir():
        for name in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
            lp = asset / name
            if lp.is_file() and not lp.is_symlink():
                non_empty = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="replace")[:400].splitlines() if ln.strip()]
                if non_empty:
                    declared = non_empty[0]
                    break
    norm = declared.lower().strip()
    if not norm:
        return "unspecified", True
    if _RESTRICTIVE_LICENSE_RE.search(norm):
        return declared, True
    if norm in _PERMISSIVE_LICENSES or any(t in norm for t in ("mit license", "apache license", "bsd license")):
        return declared, False
    return declared, True


_SCORE_META_KEYS = (
    "verified_t0_public_score", "verified_public_score", "public_score",
    "verified_t0_dev_score", "verified_dev_score", "dev_score",
)


def _finite_score(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _first_finite(mapping: dict[str, Any] | None, keys: Iterable[str]) -> float | None:
    if not isinstance(mapping, dict):
        return None
    for k in keys:
        v = _finite_score(mapping.get(k))
        if v is not None:
            return v
    return None


def intake_staging_to_delivery(
    staging_dir: Path, delivery_dir: Path, *, forbid_patterns: Iterable[str] | None = None,
    holdout_fingerprints: Path | Iterable[str] | None = None, max_overlap_rate: float = 0.0,
    host_python: Path | None = DEFAULT_HOST_PYTHON,
) -> dict[str, Any]:
    """Atomically promote clean assets `staging/` -> Host-owned `delivery/`. Zero-tolerance on blacklist & overlap."""
    if float(max_overlap_rate) > 0.0:
        raise ValueError("Known holdout overlap cannot be waived (max_overlap_rate must be 0.0)")
    raw_staging = Path(staging_dir)
    if raw_staging.is_symlink():
        raise ValueError(f"Refusing symlink staging_dir: {raw_staging}")
    staging = raw_staging.resolve()
    delivery = Path(delivery_dir).resolve()
    patterns = [(p, re.compile(p, re.IGNORECASE)) for p in (forbid_patterns or []) if str(p).strip()]
    holdout_set, overlap_configured = load_holdout_fingerprints(holdout_fingerprints)

    manifest_map: dict[str, Any] = {}
    sm_path = staging / "STAGING_MANIFEST.json"
    if sm_path.is_symlink():
        raise ValueError(f"Refusing symlink STAGING_MANIFEST.json: {sm_path}")
    if sm_path.is_file():
        manifest_in = _read_json(sm_path)
        if isinstance(manifest_in, dict) and isinstance(manifest_in.get("assets"), dict):
            manifest_map = manifest_in["assets"]

    # Build fresh atomic delivery directory so NO stale unchecked or previously rejected files ever survive.
    tmp_delivery = delivery.parent / f".{delivery.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    tmp_delivery.mkdir(parents=True, exist_ok=True)
    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    try:
        if staging.is_dir():
            for entry in sorted(staging.iterdir()):
                if entry.name == "STAGING_MANIFEST.json" or entry.name.endswith(".meta.json") or entry.name.startswith("."):
                    continue
                sidecar = staging / f"{entry.name}.meta.json"
                if sidecar.is_symlink():
                    rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": ["symlink_not_allowed"]})
                    continue
                try:
                    _assert_no_symlinks_within(entry, staging)
                except ValueError:
                    rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": ["symlink_not_allowed"]})
                    continue
                meta = dict(manifest_map.get(entry.name) or {})
                for mp in (sidecar, entry / "META.json"):
                    if mp.is_file() and not mp.is_symlink():
                        loaded = _read_json(mp)
                        if isinstance(loaded, dict):
                            meta.update(loaded)

                forbid_hits, cand_fps, extra_reasons, has_tabular = _scan_asset_forbid_and_fps(
                    entry, meta, patterns, overlap_configured, host_python=host_python,
                )
                overlap_count = len(cand_fps & holdout_set) if overlap_configured else 0
                checked = len(cand_fps) if overlap_configured else 0
                overlap_rate = round(overlap_count / checked, 6) if checked else 0.0
                unverifiable = False
                if overlap_configured:
                    if has_tabular and checked == 0 and "zero_overlap_scan_coverage" not in extra_reasons:
                        extra_reasons.append("zero_overlap_scan_coverage")
                    if (has_tabular and checked == 0) or any(r in _UNVERIFIABLE_OVERLAP_REASONS for r in extra_reasons):
                        unverifiable = True
                if not overlap_configured:
                    overlap_status = "unconfigured"
                elif overlap_count > 0:
                    overlap_status = "overlap_detected"
                elif unverifiable:
                    overlap_status = "unverifiable"
                else:
                    overlap_status = "verified_zero_overlap"
                overlap_stats = {"status": overlap_status, "checked_items": checked, "overlap_count": overlap_count, "overlap_rate": overlap_rate}

                if forbid_hits or overlap_count > 0 or extra_reasons:
                    reasons = list(dict.fromkeys(
                        (["forbid_pattern_match"] if forbid_hits else [])
                        + (["holdout_fingerprint_overlap"] if overlap_count > 0 else [])
                        + extra_reasons
                    ))
                    rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": reasons,
                                     "forbid_hits": forbid_hits[:10], "overlap_stats": overlap_stats})
                    continue

                lic_str, yellow = _detect_license(entry, meta)
                dst_tmp = tmp_delivery / entry.name
                _copy_tree_no_symlinks(entry, dst_tmp, skip_names=frozenset()) if entry.is_dir() else shutil.copy2(entry, dst_tmp)
                src_url = str(meta.get("source_url") or "").strip() or None
                fetched_at = str(meta.get("fetched_at") or "").strip() or None
                missing_prov = [k for k, v in (("source_url", src_url), ("fetched_at", fetched_at)) if v is None]
                score_meta = {k: v for k in _SCORE_META_KEYS if (v := _finite_score(meta.get(k))) is not None}
                admitted.append({
                    "asset_id": entry.name, "status": "admitted", "delivery_path": str(delivery / entry.name),
                    "sha256": _sha256_path(dst_tmp), "source_url": src_url, "fetched_at": fetched_at,
                    "admitted_at": _utc_now(), "provenance_missing": missing_prov,
                    "license": lic_str, "yellow_card": yellow, "tags": [YELLOW_CARD_LICENSE_TAG] if yellow else [],
                    "overlap_stats": overlap_stats,
                    **({"score_meta": score_meta} if score_meta else {}),
                })

        _write_json_atomic(tmp_delivery / "DELIVERY_MANIFEST.json", {"schema_version": 1, "updated_utc": _utc_now(), "assets": admitted})
        report = {
            "schema_version": 1, "updated_utc": _utc_now(), "staging_dir": str(staging), "delivery_dir": str(delivery),
            "overlap_check_status": "configured" if overlap_configured else "unconfigured",
            "admitted": admitted, "rejected": rejected,
            "yellow_carded_ids": [a["asset_id"] for a in admitted if a["yellow_card"]],
            "manifest_path": str(delivery / "DELIVERY_MANIFEST.json"),
        }
        _write_json_atomic(tmp_delivery / "INTAKE_REPORT.json", report)
        backup = delivery.parent / f".{delivery.name}.old.{os.getpid()}.{uuid.uuid4().hex[:6]}" if delivery.exists() else None
        if backup is not None:
            delivery.rename(backup)
        tmp_delivery.rename(delivery)
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
        return report
    except BaseException:
        shutil.rmtree(tmp_delivery, ignore_errors=True)
        raise


# --- 1 & 4. Handoff Validation, `NEXT_ROUND_LAUNCH_SPEC.json`, RO Mounts & Versioned Runner ---
def validate_handoff_dir(handoff_dir: Path) -> dict[str, Any]:
    raw_hdir = Path(handoff_dir)
    if raw_hdir.is_symlink():
        return {"ok": False, "errors": [f"Symlink handoff_dir refused: {raw_hdir}"], "goal_bytes": 0, "memory_md_bytes": 0,
                "residual_diagnosis_bytes": 0, "soft_reminders": [], "paths": {}}
    hdir = raw_hdir.resolve()
    goal_p, m_dir, m_idx, diag_p = hdir / "GOAL.md", hdir / "M", hdir / "M" / "INDEX.md", hdir / "RESIDUAL_DIAGNOSIS.md"
    errors: list[str] = []
    soft: list[str] = []
    for label, p in (("GOAL.md", goal_p), ("M/", m_dir), ("RESIDUAL_DIAGNOSIS.md", diag_p)):
        try:
            _assert_no_symlinks_within(p, hdir, allow_missing=True)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
    goal_bytes = goal_p.stat().st_size if (goal_p.is_file() and not goal_p.is_symlink()) else 0
    if not goal_p.is_file() or goal_bytes == 0:
        errors.append("Missing or empty GOAL.md")
    elif goal_bytes > GOAL_MAX_BYTES:
        errors.append(f"GOAL.md exceeds {GOAL_MAX_BYTES} B limit ({goal_bytes} B)")
    mem_bytes = sum(p.stat().st_size for p in m_dir.rglob("*.md") if p.is_file() and not p.is_symlink()) if (m_dir.is_dir() and not m_dir.is_symlink()) else 0
    if not m_idx.is_file() or m_idx.is_symlink():
        errors.append("Missing M/INDEX.md")
    elif mem_bytes >= MEMORY_MAX_BYTES:
        errors.append(f"Total M/*.md ({mem_bytes} B) must be < {MEMORY_MAX_BYTES} B")
    # Merged cross-round trajectory tree + round diagnosis: required, outside the M/ budget, soft size target only.
    diag_bytes = diag_p.stat().st_size if (diag_p.is_file() and not diag_p.is_symlink()) else 0
    if diag_bytes == 0:
        errors.append("Missing or empty RESIDUAL_DIAGNOSIS.md")
    elif diag_bytes > RESIDUAL_DIAGNOSIS_SOFT_MAX_BYTES:
        soft.append(f"RESIDUAL_DIAGNOSIS.md is {diag_bytes} B (>{RESIDUAL_DIAGNOSIS_SOFT_MAX_BYTES} B soft target); "
                    "compress early closed rounds to one line each.")
    return {"ok": not errors, "errors": errors, "goal_bytes": goal_bytes, "memory_md_bytes": mem_bytes,
            "residual_diagnosis_bytes": diag_bytes, "soft_reminders": soft,
            "paths": {"goal_md": str(goal_p) if goal_p.is_file() else None, "m_path": str(m_dir) if m_dir.is_dir() else None,
                      "residual_diagnosis": str(diag_p) if diag_p.is_file() else None}}


def _run_launch_preflight(spec: dict[str, Any], *, host_source: Path = DEFAULT_HOST_SOURCE) -> dict[str, Any]:
    """Structured non-fatal preflight for emitted `NEXT_ROUND_LAUNCH_SPEC.json` (Type C/forbid + remote ephemeral RO check)."""
    eff_baseline = Path(spec["baseline_dir"]).resolve()
    eff_forbids = list(spec.get("forbid_pattern") or [])
    warnings: list[str] = []
    try:
        type_c_res = _load_type_c_validator(host_source)(eff_baseline, forbid_patterns=eff_forbids)
    except Exception as exc:  # noqa: BLE001
        type_c_res = {"delivery_valid": 0, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    type_c_ok = isinstance(type_c_res, dict) and type_c_res.get("delivery_valid") == 1
    if not type_c_ok:
        err_msg = type_c_res.get("error") if isinstance(type_c_res, dict) else str(type_c_res)
        warnings.append(f"baseline_dir failed Type C / forbid preflight: {err_msg}")
    allow_bin = bool(spec.get("allow_binary_startpoint"))
    has_src = (
        eff_baseline.is_dir()
        and not eff_baseline.is_symlink()
        and any(
            p.is_file() and not p.is_symlink() and p.suffix.lower() in _RUNNABLE_SOURCE_EXTS and p.stat().st_size > 0
            for p in eff_baseline.rglob("*")
        )
    )
    if not allow_bin and not has_src:
        warnings.append("baseline_dir has no non-empty runnable source file (allow_binary_startpoint is false)")
    baseline_ok = bool(type_c_ok and (allow_bin or has_src))

    gpu_host = str(spec.get("gpu_host") or "").strip().lower()
    is_remote_gpu_host = bool(gpu_host) and gpu_host not in ("local", "localhost", "127.0.0.1", "gpu16")
    ephemeral_readonly_paths: list[str] = []
    if is_remote_gpu_host:
        ro_raw = spec.get("readonly_path") or []
        ro_list = [ro_raw] if isinstance(ro_raw, (str, Path)) else list(ro_raw)
        for ro in ro_list:
            ro_s = str(ro).strip()
            if ro_s == "/tmp" or ro_s.startswith("/tmp/") or ro_s == "/var/tmp" or ro_s.startswith("/var/tmp/"):
                ephemeral_readonly_paths.append(ro_s)
        if ephemeral_readonly_paths:
            warnings.append(
                f"Remote gpu_host={spec.get('gpu_host')} cannot see local ephemeral readonly_path(s): "
                + ", ".join(ephemeral_readonly_paths)
            )
    return {
        "ok": bool(baseline_ok and not ephemeral_readonly_paths),
        "baseline_ok": baseline_ok,
        "baseline_type_c": type_c_res,
        "ephemeral_readonly_paths": ephemeral_readonly_paths,
        "warnings": warnings,
    }


def build_next_round_launch_args(
    *, competition: str, handoff_dir: Path, baseline_dir: Path, next_run_dir: Path | None = None,
    forbid_patterns: Iterable[str] | None = None, base_launch_spec: dict[str, Any] | None = None,
    extra_overrides: dict[str, Any] | None = None, extra_readonly_paths: Iterable[str | Path] | None = None,
    baseline_switch: dict[str, Any] | None = None, host_source: Path = DEFAULT_HOST_SOURCE,
) -> dict[str, Any]:
    """Emit flat `NEXT_ROUND_LAUNCH_SPEC.json` (directly parseable by `launch_competition_rsi.py --spec`) + `NEXT_ROUND_LAUNCH_ARGS.json`."""
    if Path(handoff_dir).is_symlink():
        raise ValueError(f"Symlink handoff_dir refused: {handoff_dir}")
    hdir = Path(handoff_dir).resolve()
    spec: dict[str, Any] = {
        k: base_launch_spec[k] for k in _TRUSTED_SPEC_CARRY_KEYS
        if isinstance(base_launch_spec, dict) and base_launch_spec.get(k) not in (None, "", [])
    }
    merged_forbids = list(dict.fromkeys([
        *(list(base_launch_spec.get("forbid_pattern") or []) if isinstance(base_launch_spec, dict) else []),
        *(list(forbid_patterns or [])),
    ]))
    eff_run_dir = Path(next_run_dir).resolve() if next_run_dir else (hdir / "next_run").resolve()
    spec.update({
        "competition": competition,
        "run_dir": str(eff_run_dir),
        "goal_md": str(_assert_no_symlinks_within(hdir / "GOAL.md", hdir)),
        "m_path": str(_assert_no_symlinks_within(hdir / "M", hdir)),
        "baseline_dir": str(Path(baseline_dir).resolve()),
    })
    diag_p = hdir / "RESIDUAL_DIAGNOSIS.md"
    if diag_p.is_file():
        spec["residual_diagnosis"] = str(_assert_no_symlinks_within(diag_p, hdir))
    if merged_forbids:
        spec["forbid_pattern"] = merged_forbids
    carried_ro = spec.get("readonly_path") or []
    merged_ro = list(dict.fromkeys(str(p) for p in [
        *([carried_ro] if isinstance(carried_ro, (str, Path)) else list(carried_ro)), *list(extra_readonly_paths or []),
    ] if str(p)))
    if merged_ro:
        spec["readonly_path"] = merged_ro
    if isinstance(extra_overrides, dict):
        spec.update(extra_overrides)

    # Clear or replace stale T0 anchor metadata when switching to a new baseline_dir.
    cleared_stale_t0_fields: list[str] = []
    if isinstance(baseline_switch, dict) and baseline_switch.get("status") == "switched":
        if "startpoint_lineage_json" in spec:
            spec.pop("startpoint_lineage_json", None)
            cleared_stale_t0_fields.append("startpoint_lineage_json")
        new_t0_pub = _first_finite(baseline_switch, ("verified_t0_public_score", "verified_public_score"))
        if new_t0_pub is not None:
            if "t0_public_score" in spec and _finite_score(spec.get("t0_public_score")) != new_t0_pub:
                cleared_stale_t0_fields.append("t0_public_score")
            spec["t0_public_score"] = new_t0_pub
        elif "t0_public_score" in spec:
            spec.pop("t0_public_score", None)
            cleared_stale_t0_fields.append("t0_public_score")
        new_t0_dev = _first_finite(baseline_switch, ("verified_t0_dev_score", "verified_dev_score"))
        if new_t0_dev is not None:
            if "t0_dev_score" in spec and _finite_score(spec.get("t0_dev_score")) != new_t0_dev:
                cleared_stale_t0_fields.append("t0_dev_score")
            spec["t0_dev_score"] = new_t0_dev
        elif "t0_dev_score" in spec:
            spec.pop("t0_dev_score", None)
            cleared_stale_t0_fields.append("t0_dev_score")
        baseline_switch["cleared_stale_t0_fields"] = cleared_stale_t0_fields

    # Hard anti-dual-U invariant: force `off` so `launch_competition_rsi.py` never spawns legacy `ExecStopPost`.
    spec["post_round_u_mode"] = "off"
    if spec.get("residual_diagnosis"):
        spec.pop("competition_tree", None)

    launch_preflight = _run_launch_preflight(spec, host_source=host_source)
    spec_path = hdir / "NEXT_ROUND_LAUNCH_SPEC.json"
    _write_json_atomic(spec_path, spec)
    cli_args = ["--spec", str(spec_path), "--post-round-u-mode", "off"]
    payload = {
        "schema_version": 1, "generated_utc": _utc_now(), "post_round_u_mode": "off",
        "launch_spec_path": str(spec_path), "launch_spec": spec, "cli_args": cli_args,
        "baseline_switch": baseline_switch,
        "cleared_stale_t0_fields": cleared_stale_t0_fields,
        "launch_preflight": launch_preflight,
    }
    _write_json_atomic(hdir / "NEXT_ROUND_LAUNCH_ARGS.json", payload)
    return payload


def _discover_sensitive_descendants(root: Path) -> list[Path]:
    found: list[Path] = []
    if not root.is_dir() or root.is_symlink():
        return found
    for dp, dns, fns in os.walk(root, followlinks=False):
        dp_p = Path(dp)
        for name in list(dns):
            low = name.lower()
            if "zhitaoz" in low or low in (".kaggle", "web-research-gateway"):
                found.append((dp_p / name).resolve())
                dns.remove(name)
        for name in fns:
            low = name.lower()
            if "zhitaoz" in low or low == "kaggle.json":
                found.append((dp_p / name).resolve())
    return found


def build_readonly_mounts(
    readonly_paths: Iterable[str | Path], workspace: Path, *,
    forbidden_roots: Iterable[str | Path] | None = None,
    holdout_fingerprints: Path | str | None = None,
    host_env_file: Path | str | None = None,
    web_research_token_file: Path | str | None = None,
) -> list[str]:
    """Expand clean non-Docker Linux RO mounts, excluding ALL sensitive/truth/token/zhitaoz paths BEFORE expansion."""
    expand_ro, collect_fb = _load_u_runner_ro_helpers()
    ro_list = [Path(p).expanduser() for p in readonly_paths]
    ws = Path(workspace).resolve()
    tok_p = Path(web_research_token_file or os.environ.get("WEB_RESEARCH_TOKEN_FILE") or DEFAULT_WEB_RESEARCH_TOKEN_FILE).expanduser()
    raw_fb: list[Path] = [
        Path.home() / ".kaggle", Path.home() / ".config" / "kaggle",
        Path.home() / ".config" / "web-research-gateway", tok_p,
        *([] if not isinstance(holdout_fingerprints, (str, Path)) else [Path(holdout_fingerprints).expanduser()]),
        *([] if not host_env_file else [Path(host_env_file).expanduser()]),
        *(Path(p).expanduser() for p in (forbidden_roots or [])),
    ]
    forbidden: list[Path] = []
    for p in raw_fb:
        res = p.resolve()
        if res not in forbidden:
            forbidden.append(res)
    for raw in ro_list:
        res = raw.resolve()
        for fb in (*collect_fb(res), *_discover_sensitive_descendants(res)):
            if fb not in forbidden:
                forbidden.append(fb)
    mounts: list[str] = []
    for raw in ro_list:
        for p in expand_ro(raw, ws, forbidden_roots=forbidden, scan_descendants=True):
            pp = Path(p).resolve()
            if any(pp == fb or pp.is_relative_to(fb) or fb.is_relative_to(pp) for fb in forbidden):
                continue
            if p not in mounts and "zhitaoz" not in p.lower():
                mounts.append(p)
    return mounts


def build_outer_u_native_request(
    *, workspace: Path, evidence_dir: Path, prompt: str, readonly_paths: Iterable[str | Path],
    forbidden_roots: Iterable[str | Path] | None = None,
    holdout_fingerprints: Path | str | None = None,
    web_research_token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    web_research_bin: Path = DEFAULT_WEB_RESEARCH_BIN, web_research_url: str = DEFAULT_WEB_RESEARCH_URL,
    offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = True, enable_web_research_mcp: bool = True, strict_host_mcp: bool = False,
    shim_root: Path | None = None, channels: dict[str, Any] | None = None,
    executor: str = "codex", model_name: str = "gpt-6.2-astra", auth_mode: str = "chatgpt",
    host_source: Path = DEFAULT_HOST_SOURCE, host_python: Path = DEFAULT_HOST_PYTHON, agent_python: Path = DEFAULT_AGENT_PYTHON,
    host_env_file: Path | None = None, gateway_port: int | None = None, deadline_epoch: float | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> dict[str, Any]:
    """`channels` (from `build_research_channels`) is reused when the caller already rendered them into the prompt."""
    ws, ev = Path(workspace).resolve(), Path(evidence_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    deadline = float(deadline_epoch or (time.time() + DEFAULT_TURN_TIMEOUT_SEC))
    eff_port = int(gateway_port) if gateway_port is not None else 0
    if eff_port < 0 or eff_port > 65535:
        raise ValueError(f"Invalid gateway_port: {eff_port}")
    needs_gateway = (not offline) and (executor == "claude" or auth_mode == "gateway")
    if needs_gateway and eff_port == 0:
        raise ValueError("Live codex+gateway and claude turns require a valid gateway_port > 0 (never port 0)")
    ch = channels if channels is not None else build_research_channels(
        workspace=ws, offline=offline, public_hosts=public_hosts, enable_host_mcp=enable_host_mcp,
        enable_web_research_mcp=enable_web_research_mcp, strict_host_mcp=strict_host_mcp, shim_root=shim_root,
        host_source=host_source, agent_python=agent_python, host_env_file=host_env_file,
        web_research_bin=web_research_bin, web_research_url=web_research_url,
        web_research_token_file=web_research_token_file, deadline_epoch=deadline,
    )
    py_exe = agent_python if agent_python.is_file() else Path(sys.executable)
    native_cfg: dict[str, Any] = {
        "executor": executor, "host_source": str(Path(host_source).resolve()), "host_python": str(host_python),
        "python": str(py_exe), "python_bin": str(py_exe.parent), "threads": 4, "memory_gib": 16, "cpu_slot": 0,
        "public_hosts": ch["public_hosts"], "readonly_paths": [], "strict_readonly_mounts": True,
        "codex": str(DEFAULT_CODEX_BIN), "claude": str(DEFAULT_CLAUDE_BIN),
        **({"extra_env": {"PYTHONPATH": ch["shim_root"]}} if ch.get("shim_root") else {}),
    }
    if executor == "codex" and auth_mode == "chatgpt" and (Path.home() / ".codex" / "auth.json").is_file():
        native_cfg["codex_auth_file"] = str(Path.home() / ".codex" / "auth.json")
    schema = {"type": "object", "properties": {"summary": {"type": "string"}, "actions": {"type": "array", "items": {"type": "string"}},
              "method_updated": {"type": "boolean"}}, "required": ["summary", "actions", "method_updated"], "additionalProperties": False}
    ro_mounts = build_readonly_mounts(
        readonly_paths, ws, forbidden_roots=forbidden_roots,
        holdout_fingerprints=holdout_fingerprints, host_env_file=host_env_file,
        web_research_token_file=web_research_token_file,
    )
    if ch.get("shim_root"):
        for p_ro in (Path(ch["shim_root"]).resolve(), _KA_DIR, _locate_rsi_skills_dir(_REPO_ROOT)):
            if p_ro is not None and p_ro.exists() and str(p_ro) not in ro_mounts:
                ro_mounts.append(str(p_ro))
    return {
        "schema_version": 1, "workspace": str(ws), "evidence": str(ev), "prompt": prompt, "session": str(uuid.uuid4()),
        "resume": False, "deadline_epoch": deadline, "offline": ch["offline"], "web_search": ch["web_search"], "native": native_cfg,
        "cli": {"model": model_name, "auth_mode": auth_mode, "tools": "Read,Edit,Write,Bash,Glob,Grep",
                "allowed_tools": "Read,Edit,Write,Bash,Glob,Grep", "disallowed_tools": "Agent,Task,TeamCreate,TeamDelete,SendMessage",
                "max_turns": int(max_turns), "max_output_tokens": 32768, "json_schema": schema, "output_path": str(ws / "OUTER_U_SUMMARY.json")},
        "readonly": ro_mounts,
        "model_gateway": ({"port": eff_port, "owner": "outer-u-v3"} if eff_port > 0 else None),
        "mcp": ch["mcp"], "services": ch["services"],
    }


def _extract_forbids_from_config(cfg: dict[str, Any]) -> list[str]:
    cmd = (cfg.get("delivery_validation") or {}).get("command") or []
    tokens = shlex.split(cmd) if isinstance(cmd, str) else [str(x) for x in cmd]
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if tok == "--forbid-pattern" and i + 1 < len(tokens):
            out.append(tokens[i + 1])
        elif tok.startswith("--forbid-pattern="):
            out.append(tok.split("=", 1)[1])
    return out


def _collect_run_snapshot(run_dir: Path | None, late_lb_updates: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    snap: dict[str, Any] = {"run_dir": str(run_dir) if run_dir else None, "late_lb_updates": list(late_lb_updates or [])}
    if not run_dir:
        return snap
    raw = Path(run_dir).resolve()
    if (raw / "run" / "RESULT.json").is_file() or (raw / "LAUNCH_SPEC.json").is_file():
        outer, inner = raw, (raw / "run" if (raw / "run").is_dir() else raw)
    elif raw.name == "run" and (raw.parent / "LAUNCH_SPEC.json").is_file():
        outer, inner = raw.parent, raw
    else:
        outer, inner = raw, raw
    res, ledger = _read_json(inner / "RESULT.json"), _read_json(inner / "control" / "MID_LEDGER.json")
    launch_spec = _read_json(outer / "LAUNCH_SPEC.json")
    cfg = _read_json(inner / "CONFIG.json")
    if isinstance(res, dict):
        sel = res.get("selection") or {}
        snap.update({"run_status": res.get("status"), "selected_candidate": sel.get("candidate_id"),
                     "lines": [{"line_id": ln.get("line_id"), "task_id": ln.get("task_id"), "status": ln.get("status")}
                               for ln in ((res.get("research_process") or {}).get("lines") or [])]})
    if isinstance(ledger, dict):
        snap["mid_items"] = [{"key": k, "phase": v.get("phase"), "submission_ref": v.get("submission_ref"),
                              "public_score": v.get("public_score"), "error": (str(v.get("error") or "")[:120] or None)}
                             for k, v in (ledger.get("items") or {}).items() if isinstance(v, dict)]
    if isinstance(launch_spec, dict):
        snap["base_launch_spec"] = launch_spec
    elif isinstance(cfg, dict):
        forbids = _extract_forbids_from_config(cfg)
        snap["base_launch_spec"] = {
            **({"forbid_pattern": forbids} if forbids else {}),
            **({"score_command": (cfg.get("evaluation") or {}).get("command")} if (cfg.get("evaluation") or {}).get("command") else {}),
            **({"forbidden_symlink_root": cfg.get("forbidden_symlink_roots")} if cfg.get("forbidden_symlink_roots") else {}),
        }
    snap["gpu_jobs_summary"] = _summarize_gpu_jobs(outer, inner)
    return snap


def _gpu_job_class(status: Any, pool: Any) -> str:
    s = str(status or "").strip().lower()
    remote = pool.get("remote") if isinstance(pool, dict) else None
    # Explicit evidence only: the ledger books a job that never left the queue before the deadline as plain `failed`.
    if "queue" in s or (isinstance(remote, dict) and remote.get("not_started") and s in ("", "failed", "error")):
        return "queue_timeout"
    if s in ("completed", "succeeded", "ok", "done"):
        return "completed"
    if s in ("failed", "error"):
        return "failed"
    if s in ("stopped", "cancelled", "canceled", "killed", "preempted"):
        return "stopped"
    if not s and isinstance(pool, dict):
        turn = pool.get("turn")
        return "completed" if isinstance(turn, dict) and turn.get("completed") else ("failed" if pool.get("terminal") else "other")
    return "other"


def _summarize_gpu_jobs(outer: Path, inner: Path) -> dict[str, int] | None:
    """Compact tally over `control/GPU_BUDGET.json` jobs + `gpu-evidence/*/POOL_RESULT.json` (infra failures at a glance)."""
    budget = _read_json(inner / "control" / "GPU_BUDGET.json")
    raw_jobs = budget.get("jobs") if isinstance(budget, dict) else None
    ledger = {str(k): v for k, v in raw_jobs.items() if isinstance(v, dict)} if isinstance(raw_jobs, dict) else {}
    ev_root = outer / "gpu-evidence"
    pools = ({p.parent.name: _read_json(p) for p in sorted(ev_root.glob("*/POOL_RESULT.json"))}
             if ev_root.is_dir() and not ev_root.is_symlink() else {})
    names = list(dict.fromkeys([*ledger, *pools]))
    if not names:
        return None
    out = dict.fromkeys(("total", "completed", "failed", "stopped", "queue_timeout", "other"), 0)
    out["total"] = len(names)
    for name in names:
        out[_gpu_job_class((ledger.get(name) or {}).get("status"), pools.get(name))] += 1
    return out


def _offline_stub_turn(
    competition: str, round_id: str, evidence_rev: str, handoff_dir: Path, trial_dir: Path, snapshot: dict[str, Any],
    prior_tree: Path | None = None,
) -> dict[str, Any]:
    (handoff_dir / "M").mkdir(parents=True, exist_ok=True)
    late = snapshot.get("late_lb_updates") or []
    scored = ", ".join(f"{x.get('submission_ref')}={x.get('public_score')}" for x in late if x.get("public_score") is not None) or "pending_late_lb"
    cand = snapshot.get("selected_candidate") or "unknown"
    (handoff_dir / "GOAL.md").write_text(
        f"# Next Round Goal — {competition} (after {round_id}/{evidence_rev})\n\n"
        f"- Authoritative evidence rev: `{evidence_rev}` (late LB: `{scored}`; prior selected: `{cand}`).\n"
        f"- Keep local dev fold-safe; verify runtime activation before Kaggle MID; enforce `--post-round-u-mode off`.\n", encoding="utf-8")
    (handoff_dir / "M" / "INDEX.md").write_text(
        f"# Competition Memory — {competition}\n\n- `{round_id}/{evidence_rev}`: selected `{cand}`, late LB: `{scored}`.\n"
        f"- Never infer module ablation from flat ON/OFF scores without runtime activation logs.\n", encoding="utf-8")
    # Merged trajectory tree: carry prior node lines forward, then append this round's node under its parent.
    node_id = f"{round_id}/{evidence_rev}"
    carried: list[str] = []
    if prior_tree is not None and Path(prior_tree).is_file():
        sec = Path(prior_tree).read_text(encoding="utf-8", errors="replace").split("## 跨轮轨迹树", 1)[-1].split("\n## ", 1)[0]
        carried = [ln for ln in sec.splitlines() if ln.startswith("- node `") and not ln.startswith(f"- node `{node_id}`")]
    parent = (m.group(1) if carried and (m := re.match(r"- node `([^`]+)`", carried[-1])) else "root")
    gsum = snapshot.get("gpu_jobs_summary") or {}
    gpu_txt = (f"{gsum.get('completed', 0)}/{gsum.get('total', 0)} completed (failed={gsum.get('failed', 0)}, "
               f"stopped={gsum.get('stopped', 0)}, queue_timeout={gsum.get('queue_timeout', 0)})") if gsum else "no GPU job receipts"
    (handoff_dir / "RESIDUAL_DIAGNOSIS.md").write_text(
        f"# Residual Diagnosis — {competition}\n\n## 跨轮轨迹树\n"
        + "".join(f"{ln}\n" for ln in carried)
        + f"- node `{node_id}`: parent `{parent}`; selected `{cand}`; late LB `{scored}`; status open\n"
        f"- Closed leaves / reopen conditions: none recorded by offline stub\n"
        f"- Prior tree: {f'`{Path(prior_tree).resolve()}`' if prior_tree else 'none (first round)'}\n\n"
        f"## 本轮诊断 ({node_id})\n"
        f"- MID items: {len(snapshot.get('mid_items') or [])}; late LB records: {len(late)}; lines: {len(snapshot.get('lines') or [])}\n"
        f"- GPU jobs: {gpu_txt}\n", encoding="utf-8")
    log = trial_dir / "memory" / "changelog.md"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"- {_utc_now()} offline stub `{node_id}`: METHOD.md unchanged (no live evidence to justify an edit)\n")
    return {"summary": f"Offline stub synthesized handoff for {competition} {round_id} ({evidence_rev}).",
            "actions": ["write_handoff", "record_changelog"], "method_updated": False}


def _load_type_c_validator(host_source: Path) -> Callable[..., dict[str, Any]]:
    try:
        from rsi_ml.type_c_validator import validate_type_c_bundle  # type: ignore
    except ImportError:
        src = str(Path(host_source).resolve() / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from rsi_ml.type_c_validator import validate_type_c_bundle  # type: ignore
    return validate_type_c_bundle


def _evaluate_next_baseline(
    host_delivery_dir: Path, intake: dict[str, Any], *, previous_baseline_dir: Path,
    forbid_patterns: Iterable[str] | None = None, host_source: Path = DEFAULT_HOST_SOURCE,
    base_launch_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Q3b: adopt an admitted `next_baseline/` as next round's `baseline_dir` after static Type C + source + score-regression checks.

    Never raises and never fails the round: any miss keeps the previous baseline and records why.
    """
    prev = str(Path(previous_baseline_dir).resolve())

    def _fallback(reason: str, **extra: Any) -> dict[str, Any]:
        return {"status": "fallback_kept_previous", "reason": reason, "baseline_dir": prev, "previous_baseline_dir": prev, **extra}

    rejected = next((r for r in intake.get("rejected") or [] if r.get("asset_id") == "next_baseline"), None)
    if rejected is not None:
        return _fallback("rejected_by_intake: " + ",".join(rejected.get("reasons") or []))
    admitted_entry = next((a for a in intake.get("admitted") or [] if a.get("asset_id") == "next_baseline"), None)
    if admitted_entry is None:
        return {"status": "not_requested", "reason": None, "baseline_dir": prev, "previous_baseline_dir": prev}
    try:
        cand = Path(host_delivery_dir) / "next_baseline"
        if cand.is_symlink() or not cand.is_dir():
            return _fallback("next_baseline is not a real directory in host_delivery")
        sources = sorted(str(p.relative_to(cand)) for p in cand.rglob("*") if p.is_file() and not p.is_symlink()
                         and p.suffix.lower() in _RUNNABLE_SOURCE_EXTS and p.stat().st_size > 0)
        if not sources:
            return _fallback("no non-empty runnable source file (competition_preflight parity)")
        res = _load_type_c_validator(host_source)(cand.resolve(), forbid_patterns=list(forbid_patterns or []))
        if not isinstance(res, dict) or res.get("delivery_valid") != 1:
            return _fallback(f"validate_type_c_bundle failed: {res.get('error') if isinstance(res, dict) else res}", type_c=res)

        nb_meta: dict[str, Any] = {}
        if isinstance(admitted_entry.get("score_meta"), dict):
            nb_meta.update(admitted_entry["score_meta"])
        for k in _SCORE_META_KEYS:
            if k in admitted_entry and _finite_score(admitted_entry.get(k)) is not None:
                nb_meta[k] = admitted_entry[k]
        meta_p = cand / "META.json"
        if meta_p.is_file() and not meta_p.is_symlink():
            loaded = _read_json(meta_p)
            if isinstance(loaded, dict):
                nb_meta.update(loaded)

        cand_pub_guard = _first_finite(nb_meta, ("verified_t0_public_score", "verified_public_score", "public_score"))
        prev_t0_pub = _finite_score((base_launch_spec or {}).get("t0_public_score"))
        mode = str((base_launch_spec or {}).get("mode") or "max").strip().lower()
        if cand_pub_guard is not None and prev_t0_pub is not None:
            regressed = (cand_pub_guard > prev_t0_pub) if mode == "min" else (cand_pub_guard < prev_t0_pub)
            if regressed:
                return _fallback(
                    f"next_baseline public_score ({cand_pub_guard}) regresses vs current t0_public_score ({prev_t0_pub}, mode={mode})",
                    type_c=res, verified_public_score=cand_pub_guard, previous_t0_public_score=prev_t0_pub,
                )

        verified_t0_pub = _first_finite(nb_meta, ("verified_t0_public_score", "verified_public_score"))
        verified_t0_dev = _first_finite(nb_meta, ("verified_t0_dev_score", "verified_dev_score"))
        switched: dict[str, Any] = {
            "status": "switched", "reason": None, "baseline_dir": str(cand.resolve()), "previous_baseline_dir": prev,
            "source_files": sources[:20], "type_c": res,
            "verified_t0_public_score": verified_t0_pub,
            "verified_t0_dev_score": verified_t0_dev,
            "verified_public_score": verified_t0_pub,
        }
        if cand_pub_guard is not None and verified_t0_pub is None:
            switched["reported_public_score"] = cand_pub_guard
        return switched
    except Exception as exc:  # noqa: BLE001 - a bad candidate must never fail the round
        return _fallback(f"next_baseline evaluation error: {type(exc).__name__}: {str(exc)[:160]}")


def _check_tree_out_target(target: Path) -> None:
    if target.is_symlink() or target.parent.is_symlink():
        raise ValueError(f"Symlink competition_tree_out refused: {target}")
    if target.exists() and not target.is_file():
        raise ValueError(f"competition_tree_out must be a regular file path: {target}")


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _publish_trajectory_tree(handoff_dir: Path, rev_root: Path, rev_tok: str, competition_tree_out: Path | None) -> dict[str, Any]:
    """Snapshot the validated merged tree (`RESIDUAL_DIAGNOSIS.md`) per rev; optional competition-level writeback."""
    data = (Path(handoff_dir) / "RESIDUAL_DIAGNOSIS.md").read_bytes()
    snap = Path(rev_root) / f"TREE_{rev_tok}.md"
    _write_bytes_atomic(snap, data)
    out: dict[str, Any] = {"tree_snapshot_path": str(snap), "competition_tree_out": None}
    if competition_tree_out is not None:
        target = Path(competition_tree_out).absolute()
        try:
            _check_tree_out_target(target)  # re-checked at publish time: the path may have changed during the turn
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_bytes_atomic(target, data)
            out["competition_tree_out"] = {"status": "written", "path": str(target), "bytes": len(data)}
        except (OSError, ValueError) as exc:
            out["competition_tree_out"] = {"status": "refused", "path": str(target), "reason": f"{type(exc).__name__}: {exc}"}
    return out


def _rev_sort_key(rev: str) -> tuple[int, int, str]:
    m = re.search(r"(\d+)$", str(rev or "").strip())
    return (1, int(m.group(1)), str(rev)) if m else (0, 0, str(rev))


def _next_attempt_dir(rev_root: Path) -> tuple[int, Path]:
    rev_root.mkdir(parents=True, exist_ok=True)
    nums = [int(m.group(1)) for p in rev_root.iterdir() if p.is_dir() and (m := re.fullmatch(r"attempt_(\d+)", p.name))]
    nxt = (max(nums) + 1) if nums else 1
    ad = rev_root / f"attempt_{nxt:02d}"
    ad.mkdir(parents=True, exist_ok=False)
    return nxt, ad


def run_outer_u_turn(
    *, competition: str, round_id: str, evidence_rev: str, out_dir: Path, u_workspace_dir: Path, baseline_dir: Path,
    run_dir: Path | None = None, next_run_dir: Path | None = None, staging_dir: Path | None = None,
    forbid_patterns: Iterable[str] | None = None, holdout_fingerprints: Path | Iterable[str] | None = None,
    late_lb_updates: list[dict[str, Any]] | None = None, base_launch_spec: dict[str, Any] | None = None,
    readonly_paths: Iterable[str | Path] | None = None, forbidden_roots: Iterable[str | Path] | None = None,
    offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = True, enable_web_research_mcp: bool = True, strict_host_mcp: bool = False,
    web_research_token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    web_research_bin: Path = DEFAULT_WEB_RESEARCH_BIN, web_research_url: str = DEFAULT_WEB_RESEARCH_URL,
    prior_tree: Path | None = None, competition_tree_out: Path | None = None,
    timeout_seconds: float = DEFAULT_TURN_TIMEOUT_SEC, max_turns: int = DEFAULT_MAX_TURNS,
    executor: str = "codex", model_name: str = "gpt-6.2-astra", auth_mode: str = "chatgpt",
    host_source: Path = DEFAULT_HOST_SOURCE, host_python: Path = DEFAULT_HOST_PYTHON, agent_python: Path = DEFAULT_AGENT_PYTHON,
    host_env_file: Path | None = None, gateway_port: int | None = None,
    turn_runner: Callable[[dict[str, Any], Path, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if float(timeout_seconds) <= 0 or int(max_turns) <= 0:
        raise ValueError("timeout_seconds and max_turns must be positive")
    # Q1: the prior trajectory tree is mounted read-only; the competition tree is written back only after a valid handoff.
    if prior_tree is not None and (Path(prior_tree).is_symlink() or not Path(prior_tree).is_file()):
        raise ValueError(f"prior_tree must be a regular non-symlink file: {prior_tree}")
    if competition_tree_out is not None:
        _check_tree_out_target(Path(competition_tree_out))
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    shim_root = ensure_checkout_import_binding(_REPO_ROOT, out_root)
    run_mode = "custom_runner" if turn_runner is not None else ("offline_stub" if offline else "live")
    comp_tok, round_tok, rev_tok = _safe_token(competition), _safe_token(round_id), _safe_token(evidence_rev)
    scope_dir = out_root / run_mode / comp_tok / round_tok
    scope_dir.mkdir(parents=True, exist_ok=True)
    trigger_key = f"{run_mode}::{competition}::{round_id}::{evidence_rev}"
    scope_key = f"{run_mode}::{competition}::{round_id}"
    receipt_path = scope_dir / f"OUTER_U_RECEIPT_{rev_tok}.json"
    index_path = out_root / "OUTER_U_RECEIPTS_INDEX.json"

    with (out_root / ".outer_u_v3.lock").open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        idx = _read_json(index_path) if index_path.is_file() else {}
        idx = idx if isinstance(idx, dict) else {}
        revs = idx.setdefault("revisions", {})
        if receipt_path.is_file():
            existing = _read_json(receipt_path) or {}
            if existing.get("status") == "executed" and (
                existing.get("run_mode"), existing.get("competition"), existing.get("round_id"), existing.get("evidence_rev")
            ) == (run_mode, competition, round_id, evidence_rev):
                return {"status": "already_completed", "run_mode": run_mode, "competition": competition,
                        "round_id": round_id, "evidence_rev": evidence_rev, "receipt_path": str(receipt_path),
                        "existing_receipt": existing}

        # Fail-closed validation of holdout_fingerprints BEFORE starting any turn.
        load_holdout_fingerprints(holdout_fingerprints)

        rev_root = scope_dir / "revs" / rev_tok
        attempt_num, attempt_dir = _next_attempt_dir(rev_root)
        sandbox_ws = attempt_dir / "sandbox"
        handoff_dir = sandbox_ws / "handoff"
        default_staging_dir = handoff_dir / "staging"
        trial_dir = sandbox_ws / "trial_method"
        evidence_dir = attempt_dir / "evidence"
        host_delivery_dir = rev_root / "host_delivery"  # Host-exclusive: outside sandbox writable root!
        for d in (handoff_dir, default_staging_dir, evidence_dir):
            d.mkdir(parents=True, exist_ok=True)

        ws_mgr = UWorkspace(u_workspace_dir)
        base_main_sha = ws_mgr.export_main_snapshot(trial_dir)
        snapshot = _collect_run_snapshot(Path(run_dir).resolve() if run_dir else None, late_lb_updates=late_lb_updates)
        if base_launch_spec is not None:
            if snapshot.get("base_launch_spec") is not None:
                snapshot["historical_launch_spec"] = snapshot["base_launch_spec"]
            snapshot["base_launch_spec"] = dict(base_launch_spec)
        snapshot_path = evidence_dir / "EVIDENCE_SNAPSHOT.json"
        _write_json_atomic(snapshot_path, snapshot)
        eff_spec = base_launch_spec if base_launch_spec is not None else snapshot.get("base_launch_spec")
        eff_staging_hint = Path(staging_dir) if staging_dir else default_staging_dir
        explicit_ro = [*list(readonly_paths or []), *([Path(run_dir).resolve()] if run_dir else [])]
        ro_inputs = [*explicit_ro, *([Path(prior_tree).resolve()] if prior_tree else []), snapshot_path]
        eff_forbidden_roots = [
            *list(forbidden_roots or []),
            *(list(eff_spec.get("forbidden_symlink_root") or []) if isinstance(eff_spec, dict) else []),
        ]
        eff_forbids = list(dict.fromkeys([
            *(list(eff_spec.get("forbid_pattern") or []) if isinstance(eff_spec, dict) else []),
            *(list(forbid_patterns or [])),
        ]))

        budget = None
        eff_gw_port = int(gateway_port) if gateway_port is not None else 0
        turn_deadline = time.time() + float(timeout_seconds)
        ch: dict[str, Any] = {}
        layer3_quota, prefed_reports = "", ""
        try:
            if run_mode == "live":
                import rsi_agent  # type: ignore
                if Path(rsi_agent.__file__).resolve().parent != _KA_DIR:
                    raise RuntimeError(f"Checkout binding violated: rsi_agent resolved to {rsi_agent.__file__}")
                if eff_gw_port == 0:
                    api_key = os.environ.get("KAGGLE_AUTO_API_KEY") or os.environ.get("KAGGLE_PHANROUTER_API_KEY") or ""
                    if (executor == "claude" or auth_mode == "gateway") and not api_key:
                        raise ValueError("Live codex+gateway / claude requires --gateway-port > 0 or KAGGLE_AUTO_API_KEY for managed ModelBudget")
                    from rsi_agent.director_budget import ModelBudget  # type: ignore
                    now = time.time()
                    m_cfg = {"name": model_name, "auth_mode": auth_mode, "max_output_tokens": 32768}
                    budget = ModelBudget(attempt_dir / "budget", {"started_epoch": now, "model": m_cfg, "director_model": m_cfg,
                                         "budget": {"deadline_epoch": turn_deadline, "model_requests": None, "request_bytes": None,
                                                    "max_output_tokens": 32768, "gpu_seconds": 0}})
                    eff_gw_port = budget.start(api_key or "codex-subscription-local")
                    budget.owner_models["outer-u-v3"] = m_cfg
                    budget.owner_phases["outer-u-v3"] = "outer_u"
                    budget.owner_deadlines["outer-u-v3"] = turn_deadline
                    budget.owner_workspaces["outer-u-v3"] = str(sandbox_ws)
                if eff_gw_port <= 0:
                    raise ValueError("Live native turn requires a bound gateway port > 0")

            # Channels are resolved once so the contract shows exactly what the request mounts (incl. MCP degradation).
            ch = build_research_channels(
                workspace=sandbox_ws, offline=offline, public_hosts=public_hosts, enable_host_mcp=enable_host_mcp,
                enable_web_research_mcp=enable_web_research_mcp, strict_host_mcp=strict_host_mcp, shim_root=shim_root,
                host_source=host_source, agent_python=agent_python, host_env_file=host_env_file,
                web_research_bin=web_research_bin, web_research_url=web_research_url,
                web_research_token_file=web_research_token_file, deadline_epoch=turn_deadline,
            )
            layer3_quota = (
                _probe_web_research_quota(web_research_bin=web_research_bin, web_research_url=web_research_url,
                                          web_research_token_file=web_research_token_file)
                if ch.get("web_research") else ("不可用（--offline）" if offline else "不可用（本轮未启用 `web_research` 通道）")
            )
            prefed_reports = _detect_prefed_reports(readonly_paths)
            prompt = (
                f"{(trial_dir / 'METHOD.md').read_text(encoding='utf-8', errors='replace').rstrip()}\n\n"
                + _render_contract_and_trigger(
                    run_mode=run_mode, competition=competition, round_id=round_id, evidence_rev=evidence_rev,
                    attempt_num=attempt_num, max_turns=max_turns, timeout_seconds=timeout_seconds, deadline_epoch=turn_deadline,
                    handoff_dir=handoff_dir, staging_dir=eff_staging_hint, trial_dir=trial_dir,
                    trial_branch=ws_mgr.branch_name(competition, round_id, evidence_rev), base_main_sha=base_main_sha,
                    forbid_patterns=eff_forbids, channels=ch, layer3_quota=layer3_quota, prefed_reports=prefed_reports,
                    soft_reminders=ws_mgr.collect_soft_reminders(trial_dir, competition, round_id, base_ref=base_main_sha),
                    snapshot_path=snapshot_path, prior_tree=prior_tree, readonly_inputs=explicit_ro,
                    executor=executor,
                )
            )
            request = build_outer_u_native_request(
                workspace=sandbox_ws, evidence_dir=evidence_dir, prompt=prompt, readonly_paths=ro_inputs,
                forbidden_roots=eff_forbidden_roots, holdout_fingerprints=holdout_fingerprints if isinstance(holdout_fingerprints, (str, Path)) else None,
                web_research_token_file=web_research_token_file, offline=offline, public_hosts=public_hosts,
                enable_host_mcp=enable_host_mcp, enable_web_research_mcp=enable_web_research_mcp, shim_root=shim_root,
                channels=ch, executor=executor, model_name=model_name, auth_mode=auth_mode, host_source=host_source,
                host_python=host_python, agent_python=agent_python, host_env_file=host_env_file, gateway_port=eff_gw_port or None,
                deadline_epoch=turn_deadline, max_turns=max_turns,
            )
            _write_json_atomic(evidence_dir / "OUTER_U_REQUEST.json", request)

            if turn_runner is not None:
                res_raw = turn_runner(request, handoff_dir, trial_dir)
                if isinstance(res_raw, tuple) and len(res_raw) == 2:
                    rc, turn_summary = int(res_raw[0]), res_raw[1]
                else:
                    rc, turn_summary = (int(res_raw.get("exit_code", 0)) if isinstance(res_raw, dict) else 0), res_raw
            elif offline:
                rc = 0
                turn_summary = _offline_stub_turn(competition, round_id, evidence_rev, handoff_dir, trial_dir, snapshot,
                                                  prior_tree=prior_tree)
            else:
                from rsi_agent import director_native  # type: ignore
                rc = int(director_native.run_native_turn(host_source, request, evidence_dir, host_python=host_python))
                turn_summary = _read_json(Path(request["cli"]["output_path"])) or {"exit_code": rc}
        finally:
            if budget is not None:
                budget.close()

        channels_rec = {k: ch.get(k) for k in ("host_mcp", "mcp_degraded_reason", "web_search", "web_research")}
        hcheck = validate_handoff_dir(handoff_dir) if rc == 0 else {
            "ok": False, "errors": [f"Turn exited with code {rc}"], "goal_bytes": 0, "memory_md_bytes": 0,
            "residual_diagnosis_bytes": 0, "soft_reminders": [], "paths": {},
        }
        if rc != 0 or not hcheck["ok"]:
            fail_rec = {
                "schema_version": 1, "status": "failed", "run_mode": run_mode, "competition": competition,
                "round_id": round_id, "evidence_rev": evidence_rev, "attempt": attempt_num, "exit_code": rc or 1,
                "completed_utc": _utc_now(), "evidence_dir": str(evidence_dir), "research_channels": channels_rec,
                "handoff_validation": hcheck, "turn_summary": turn_summary,
            }
            _write_json_atomic(attempt_dir / "ATTEMPT_RECEIPT.json", fail_rec)
            return {"status": "failed", "run_mode": run_mode, "competition": competition, "round_id": round_id,
                    "evidence_rev": evidence_rev, "attempt": attempt_num, "exit_code": fail_rec["exit_code"],
                    "attempt_receipt_path": str(attempt_dir / "ATTEMPT_RECEIPT.json"), "receipt": fail_rec}

        # Publish ONLY after turn & handoff succeed: commit trial (from base_main_sha), atomic Host delivery, launch spec, receipt.
        trial_commit = ws_mgr.sync_and_commit_trial(
            competition, round_id, evidence_rev, trial_dir,
            f"outer-u {competition} {round_id} {evidence_rev}", base_main_sha=base_main_sha,
        )
        intake = intake_staging_to_delivery(
            eff_staging_hint, host_delivery_dir, forbid_patterns=eff_forbids, holdout_fingerprints=holdout_fingerprints,
            host_python=host_python,
        )
        # Q3/Q3b: admitted assets are mounted read-only next round; an admitted, valid `next_baseline/` becomes T0.
        baseline_switch = _evaluate_next_baseline(
            host_delivery_dir, intake, previous_baseline_dir=baseline_dir, forbid_patterns=eff_forbids,
            host_source=host_source, base_launch_spec=eff_spec,
        )
        extra_ro = [str(host_delivery_dir.resolve())] if intake.get("admitted") else []
        if baseline_switch["status"] == "switched":
            extra_ro.append(baseline_switch["previous_baseline_dir"])
        largs = build_next_round_launch_args(
            competition=competition, handoff_dir=handoff_dir, baseline_dir=Path(baseline_switch["baseline_dir"]),
            next_run_dir=next_run_dir, forbid_patterns=eff_forbids, base_launch_spec=eff_spec,
            extra_readonly_paths=extra_ro, baseline_switch=baseline_switch, host_source=host_source,
        )
        tree = _publish_trajectory_tree(handoff_dir, rev_root, rev_tok, competition_tree_out)
        receipt = {
            "schema_version": 1, "status": "executed", "run_mode": run_mode, "competition": competition,
            "round_id": round_id, "evidence_rev": evidence_rev, "turn_mode": run_mode, "attempt": attempt_num,
            "exit_code": 0, "completed_utc": _utc_now(), "offline": bool(offline),
            "public_hosts": request["native"]["public_hosts"], "readonly_mount_count": len(request["readonly"]),
            "timeout_seconds": float(timeout_seconds), "max_turns": int(max_turns),
            "research_channels": channels_rec, "layer3_quota": layer3_quota, "prefed_reports": prefed_reports,
            "prior_tree": str(Path(prior_tree).resolve()) if prior_tree else None, **tree,
            "handoff_dir": str(handoff_dir), "host_delivery_dir": str(host_delivery_dir), "evidence_dir": str(evidence_dir),
            "handoff_validation": hcheck,
            "next_round_launch_spec_path": largs["launch_spec_path"],
            "next_round_launch_args_path": str(handoff_dir / "NEXT_ROUND_LAUNCH_ARGS.json"),
            "baseline_switch": largs["baseline_switch"],
            "launch_preflight": largs["launch_preflight"],
            "post_round_u_mode": largs["post_round_u_mode"], "u_workspace": trial_commit, "intake": intake, "turn_summary": turn_summary,
        }
        _write_json_atomic(attempt_dir / "ATTEMPT_RECEIPT.json", receipt)
        _write_json_atomic(receipt_path, receipt)
        revs[trigger_key] = {
            "run_mode": run_mode, "competition": competition, "round_id": round_id, "evidence_rev": evidence_rev,
            "status": "executed", "attempt": attempt_num, "receipt_path": str(receipt_path), "completed_utc": receipt["completed_utc"],
        }
        latest_map = idx.setdefault("latest_succeeded", {})
        prev_latest = latest_map.get(scope_key)
        if not isinstance(prev_latest, dict) or _rev_sort_key(evidence_rev) >= _rev_sort_key(str(prev_latest.get("evidence_rev") or "")):
            latest_map[scope_key] = {"evidence_rev": evidence_rev, "receipt_path": str(receipt_path), "completed_utc": receipt["completed_utc"]}
        _write_json_atomic(index_path, idx)
        return {"status": "executed", "run_mode": run_mode, "competition": competition, "round_id": round_id,
                "evidence_rev": evidence_rev, "turn_mode": run_mode, "attempt": attempt_num,
                "receipt_path": str(receipt_path), "receipt": receipt}
