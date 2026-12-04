"""Advisory-only stability & on-demand confirmation engine for Name That LLM.

Locks 0.729 (59005070) as baseline anchor, executes real candidate bundle code (never cached
prediction CSV/OOF files) on Kaushik 5-fold honest OOF + Lumibee PB-115 + official train.csv,
scores Full (k=18) / Sparse (k=1..4) / Singleton (k=1) / Mixed (#753053) with 3->7/10 seed
expansion and atomic locked confirm ledger guard.

Runtime environment:
  Real evaluation requires a CPU ML Python environment with NumPy, pandas, SciPy, scikit-learn,
  PyArrow, and LightGBM (e.g.
  `/mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/.venv/bin/python`
  with `CUDA_VISIBLE_DEVICES=""`).

CPU minimum evaluation contract (fail-closed):
  - Accepts `.ipynb`, `.py`, or bundle directory; loads sibling `.py` modules and `ll_model.json`
    from `bundle_dir` automatically (`%%writefile` cells in `.ipynb` override siblings).
  - Requires executable `v1_stage.py`, `pngy_residual.py`, and `ll_model` (embedded or sibling JSON).
  - `v1_token_features.py`: only adapted to precomputed CPU `paired_token_features.parquet` when
    absent or matching `OFFICIAL_V1_TOKEN_FEATURES_SHA256`; custom modifications fail closed with
    `ValueError` instead of being silently overwritten.
  - Recognized Stage-1/2 CLI flags (`--hybrid-alpha`, `--max-cover`, `--sinkhorn`,
    `--sinkhorn_target_mix`, `--w-override`, `--marg-w`, `--marg-href`), Stage-2 queue/ramp/legacy
    formulas, and Stage-3 sibling-odds/typographic rules are parsed strictly via AST/shlex and
    executed faithfully; unparseable or unsupported edits fail closed with `ValueError`.
  - Embedded `train_rows=2699` legacy weights and `entropy_ref` are NEVER reused for scoring:
    legacy 54-dim LR heads are strictly refitted per training fold (zero Fold-4 rows; fail-closed if
    non-refittable) and `entropy_ref` is computed per training fold from Stage-1 OOF entropy.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from typing import Any, Iterator
import warnings

DEFAULT_DATA_ROOT = Path("/mnt/disk3/zengzhitao/shared-resources/ntl-open-data")
DEFAULT_ANCHOR_PATH = DEFAULT_DATA_ROOT / "baselines" / "59005070-0729" / "ntl-medal-v1-clean-0730-ramp.ipynb"
DEFAULT_LEDGER_PATH = DEFAULT_DATA_ROOT / "confirm_ledger.json"
ANCHOR_REF, ANCHOR_PUBLIC_LB = "59005070", 0.729
ANCHOR_SHA256 = "c32e809e5f3cee62248c921b8e9db6fd72c9a5f85bdee67b85fed619ffd57496"
OFFICIAL_V1_TOKEN_FEATURES_SHA256 = "8e5e7b4c620ab933238d5e393e790d7443cd31a1045a94f2270ad9300e90b73d"
CONFIRM_FOLD, DEV_FOLDS = 4, (0, 1, 2, 3)
SEED_POOL = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
FORBIDDEN_CACHE_SUFFIXES = frozenset({".csv", ".parquet", ".npz", ".npy", ".tsv", ".feather", ".json"})
DEFAULT_SPACED_OK = frozenset({"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"})
SPARSE_PLAN, MIXED_K_CYCLE = (1, 1, 2, 2, 3, 4, 2, 3), (1, 1, 2, 2, 3, 4, 6, 8, 10, 12)
CPU_ML_ENV_HINT = (
    "Requires CPU ML Python env with NumPy, pandas, SciPy, scikit-learn, PyArrow, and LightGBM "
    "(e.g. /mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/.venv/bin/python with CUDA_VISIBLE_DEVICES='')."
)

# Frozen upstream 150-prompt 5-fold split of `dhruvtibarewal/nlm-l24-adapters-v5` (30 prompts/fold).
# Used deterministically without touching ground-truth labels `y` at runtime.
KAUSHIK_L24_FOLD_PROMPTS: tuple[tuple[str, ...], ...] = (
    ("p000", "p003", "p009", "p014", "p022", "p035", "p037", "p038", "p049", "p057", "p059", "p060", "p069", "p081", "p085", "p088", "p089", "p100", "p104", "p109", "p111", "p112", "p114", "p115", "p121", "p124", "p133", "p134", "p137", "p139"),
    ("p002", "p005", "p018", "p023", "p030", "p034", "p040", "p041", "p042", "p044", "p051", "p062", "p066", "p070", "p078", "p084", "p091", "p095", "p096", "p103", "p106", "p116", "p122", "p128", "p131", "p135", "p136", "p140", "p145", "p149"),
    ("p004", "p012", "p019", "p020", "p024", "p027", "p028", "p033", "p046", "p053", "p056", "p065", "p067", "p072", "p073", "p074", "p083", "p086", "p087", "p090", "p097", "p098", "p099", "p101", "p125", "p141", "p142", "p144", "p146", "p148"),
    ("p001", "p006", "p008", "p011", "p015", "p029", "p031", "p032", "p036", "p039", "p043", "p045", "p048", "p050", "p054", "p055", "p061", "p076", "p077", "p080", "p082", "p093", "p094", "p102", "p107", "p117", "p119", "p127", "p129", "p143"),
    ("p007", "p010", "p013", "p016", "p017", "p021", "p025", "p026", "p047", "p052", "p058", "p063", "p064", "p068", "p071", "p075", "p079", "p092", "p105", "p108", "p110", "p113", "p118", "p120", "p123", "p126", "p130", "p132", "p138", "p147"),
)
KAUSHIK_L24_PROMPT_FOLDS: dict[str, int] = {
    pid: fold_idx for fold_idx, pids in enumerate(KAUSHIK_L24_FOLD_PROMPTS) for pid in pids
}

CLI_FLAG_MAP: dict[str, str] = {
    "--hybrid-alpha": "hybrid_alpha",
    "--max-cover": "max_cover",
    "--sinkhorn": "sinkhorn",
    "--sinkhorn_target_mix": "sinkhorn_mix",
    "--sinkhorn-target-mix": "sinkhorn_mix",
    "--w-override": "w_override",
    "--marg-w": "marg_w",
    "--marg-href": "marg_href",
}
DEFAULT_CLI_PARAMS: dict[str, float] = {
    "hybrid_alpha": 0.20,
    "max_cover": 0.30,
    "sinkhorn": 0.30,
    "sinkhorn_mix": 0.35,
    "w_override": 0.0,
    "marg_w": 1.2,
    "marg_href": 0.90,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


@contextmanager
def _ledger_lock(ledger_path: Path) -> Iterator[None]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.parent / f"{ledger_path.name}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def resolve_candidate_bundle(path: Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candidate bundle not found: {p}")
    if p.is_file():
        suf = p.suffix.lower()
        if suf in FORBIDDEN_CACHE_SUFFIXES:
            raise ValueError(f"Refusing cached prediction/artifact file ({suf}); pass real executable bundle: {p}")
        if suf not in (".ipynb", ".py"):
            raise ValueError(f"Unsupported candidate bundle format {suf!r}; expected .ipynb, .py, or dir")
        entry, bdir = p, p.parent
    else:
        bdir, entry = p, None
        mp = bdir / "kernel-metadata.json"
        if mp.is_file():
            cf = json.loads(mp.read_text(encoding="utf-8")).get("code_file", "")
            if cf and (bdir / cf).is_file():
                cand = bdir / cf
                if cand.suffix.lower() in FORBIDDEN_CACHE_SUFFIXES:
                    raise ValueError(f"Refusing cached prediction/artifact file ({cand.suffix.lower()}): {cand}")
                if cand.suffix.lower() not in (".ipynb", ".py"):
                    raise ValueError(f"Unsupported bundle metadata code_file {cand.suffix.lower()!r}: {cand}")
                entry = cand
        if entry is None:
            cands = sorted(q for q in bdir.iterdir() if q.is_file() and q.suffix.lower() in (".ipynb", ".py"))
            if not cands:
                raise ValueError(f"No executable .ipynb/.py found in bundle directory: {bdir}")
            entry = cands[0]
    mf = bdir / "kernel-metadata.json"
    meta = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
    h, entry_sha = hashlib.sha256(), sha256_file(entry)
    h.update(f"entry:{entry.name}:{entry_sha}\n".encode("utf-8"))
    for ex in sorted(
        q for q in bdir.iterdir()
        if q.is_file() and q != entry and q.suffix.lower() in (".py", ".zip", ".json") and q.name != "BASELINES_MANIFEST.json"
    ):
        h.update(f"{ex.name}:{sha256_file(ex)}\n".encode("utf-8"))
    return {"entry": entry, "bundle_dir": bdir, "entry_sha256": entry_sha, "bundle_sha256": h.hexdigest(), "metadata": meta}


def _eval_const_float(node: ast.AST, env: dict[str, Any] | None = None) -> float | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, float)):
            v = float(node.value)
            return v if math.isfinite(v) else None
        if isinstance(node.value, str):
            try:
                v = float(node.value.strip())
                return v if math.isfinite(v) else None
            except ValueError:
                return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_const_float(node.operand, env)
        if inner is None:
            return None
        return inner if isinstance(node.op, ast.UAdd) else -inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        lhs = _eval_const_float(node.left, env)
        rhs = _eval_const_float(node.right, env)
        if lhs is None or rhs is None:
            return None
        if isinstance(node.op, ast.Add):
            v = lhs + rhs
        elif isinstance(node.op, ast.Sub):
            v = lhs - rhs
        elif isinstance(node.op, ast.Mult):
            v = lhs * rhs
        else:
            if rhs == 0.0:
                return None
            v = lhs / rhs
        return v if math.isfinite(v) else None
    if isinstance(node, ast.Name) and env is not None and node.id in env:
        raw = env[node.id]
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        if isinstance(raw, str):
            try:
                v = float(raw.strip())
                return v if math.isfinite(v) else None
            except ValueError:
                return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("str", "repr", "float") and len(node.args) == 1 and not node.keywords:
        return _eval_const_float(node.args[0], env)
    return None


def _clean_jupyter_source(src: str) -> tuple[str, list[str]]:
    py_lines: list[str] = []
    shell_lines: list[str] = []
    for ln in src.splitlines():
        s = ln.lstrip()
        if s.startswith("!"):
            shell_lines.append(s[1:].strip())
            py_lines.append("pass" if len(ln) == len(s) else ln[: len(ln) - len(s)] + "pass")
        elif s.startswith("%"):
            py_lines.append("pass" if len(ln) == len(s) else ln[: len(ln) - len(s)] + "pass")
        else:
            py_lines.append(ln)
    return "\n".join(py_lines), shell_lines


def _parse_module_arg_defaults(mods: dict[str, str]) -> dict[str, float]:
    out = dict(DEFAULT_CLI_PARAMS)
    for mod_name in ("infer.py", "v1_stage.py"):
        src = mods.get(mod_name)
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
                continue
            flags = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            matched = [CLI_FLAG_MAP[fl] for fl in flags if fl in CLI_FLAG_MAP]
            if not matched:
                continue
            for kw in node.keywords:
                if kw.arg == "default":
                    val = _eval_const_float(kw.value)
                    if val is not None:
                        for key in matched:
                            # Keep Stage-1 sinkhorn default at 0.30 unless explicitly overridden by CLI invocation
                            if key == "sinkhorn" and mod_name == "infer.py" and val == 0.0:
                                continue
                            out[key] = val
    return out


def _parse_shlex_tokens(tokens: list[str], found: dict[str, float], context: str) -> None:
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in CLI_FLAG_MAP:
            key = CLI_FLAG_MAP[tok]
            if i + 1 >= len(tokens):
                raise ValueError(f"Recognized CLI flag {tok!r} missing value in {context}")
            raw_v = tokens[i + 1]
            try:
                v = float(raw_v)
                if not math.isfinite(v):
                    raise ValueError("non-finite")
            except ValueError as exc:
                raise ValueError(f"Cannot parse float value {raw_v!r} for recognized CLI flag {tok!r} in {context}") from exc
            found[key] = v
            i += 2
            continue
        matched_eq = False
        for fl, key in CLI_FLAG_MAP.items():
            pref = fl + "="
            if tok.startswith(pref):
                raw_v = tok[len(pref):]
                try:
                    v = float(raw_v)
                    if not math.isfinite(v):
                        raise ValueError("non-finite")
                except ValueError as exc:
                    raise ValueError(f"Cannot parse float value {raw_v!r} for recognized CLI flag {fl!r} in {context}") from exc
                found[key] = v
                matched_eq = True
                break
        i += 1
        if matched_eq:
            continue


def _extract_cli_float_args(orch_sources: list[str], defaults: dict[str, float]) -> dict[str, float]:
    found: dict[str, float] = {}
    for idx, src in enumerate(orch_sources):
        cleaned, shell_lines = _clean_jupyter_source(src)
        for sh in shell_lines:
            if any(fl in sh for fl in CLI_FLAG_MAP):
                try:
                    toks = shlex.split(sh)
                except ValueError as exc:
                    raise ValueError(f"Malformed shell quoting for recognized CLI flag in cell {idx}: {exc}") from exc
                _parse_shlex_tokens(toks, found, f"shell line cell {idx}")
        try:
            tree = ast.parse(cleaned)
        except SyntaxError as exc:
            if any(fl in src for fl in CLI_FLAG_MAP):
                raise ValueError(f"SyntaxError in cell {idx} containing recognized CLI flags: {exc}") from exc
            continue
        env: dict[str, Any] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                val = _eval_const_float(stmt.value, env)
                if val is not None:
                    env[stmt.targets[0].id] = val
        # Track nodes inside add_argument(...) calls so parser definitions are not mistaken for invocations
        add_arg_nodes: set[int] = set()
        list_elt_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                for sub in ast.walk(node):
                    add_arg_nodes.add(id(sub))
            elif isinstance(node, (ast.List, ast.Tuple)):
                for elt in node.elts:
                    list_elt_nodes.add(id(elt))
        for node in ast.walk(tree):
            if id(node) in add_arg_nodes:
                continue
            if isinstance(node, (ast.List, ast.Tuple)):
                elts = node.elts
                j = 0
                while j < len(elts):
                    e = elts[j]
                    if isinstance(e, ast.Constant) and isinstance(e.value, str):
                        sval = e.value.strip()
                        if sval in CLI_FLAG_MAP:
                            if j + 1 >= len(elts):
                                raise ValueError(f"Recognized CLI flag {sval!r} missing argument in command list (cell {idx})")
                            fv = _eval_const_float(elts[j + 1], env)
                            if fv is None:
                                raise ValueError(
                                    f"Cannot statically parse value for recognized CLI flag {sval!r} in cell {idx}: "
                                    f"{ast.unparse(elts[j + 1]) if hasattr(ast, 'unparse') else type(elts[j + 1]).__name__}"
                                )
                            found[CLI_FLAG_MAP[sval]] = fv
                            j += 2
                            continue
                        matched_eq = False
                        for fl, key in CLI_FLAG_MAP.items():
                            if sval.startswith(fl + "="):
                                raw_v = sval[len(fl) + 1 :]
                                try:
                                    fv = float(raw_v)
                                    if not math.isfinite(fv):
                                        raise ValueError("non-finite")
                                except ValueError as exc:
                                    raise ValueError(f"Cannot parse float value {raw_v!r} for recognized CLI flag {fl!r} in cell {idx}") from exc
                                found[key] = fv
                                matched_eq = True
                                break
                        if matched_eq:
                            j += 1
                            continue
                    j += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in list_elt_nodes:
                sval = node.value.strip()
                # Parse command strings (e.g. "--hybrid-alpha 0.50", "python v1_stage.py --hybrid-alpha=0.50")
                # without false-triggering on arbitrary prose/docstrings
                is_cmd_str = (
                    "\n" not in sval
                    and (" " in sval or "=" in sval)
                    and any(fl in sval for fl in CLI_FLAG_MAP)
                    and (
                        sval.startswith("--")
                        or any(k in sval for k in ("v1_stage.py", "infer.py", "python"))
                        or any((fl + "=") in sval for fl in CLI_FLAG_MAP)
                    )
                )
                if is_cmd_str:
                    try:
                        toks = shlex.split(sval)
                    except ValueError as exc:
                        raise ValueError(f"Malformed CLI string for recognized flag in cell {idx}: {exc}") from exc
                    if any(t in CLI_FLAG_MAP or any(t.startswith(fl + "=") for fl in CLI_FLAG_MAP) for t in toks):
                        _parse_shlex_tokens(toks, found, f"string literal cell {idx}")
    merged = dict(defaults)
    merged.update(found)
    return merged


def _extract_reader_weights(code: str) -> dict[str, float]:
    defaults = {"q14v5": 3.0, "q8v5": 2.0, "ll8v5": 1.0}
    out: dict[str, float] = {}
    for rn, df in defaults.items():
        pat = rf"""['"]name['"]\s*:\s*['"]{rn}['"][^}}]*?['"]w['"]\s*:\s*([^,\}}\s]+)"""
        m = re.search(pat, code)
        if m:
            raw = m.group(1).strip().strip("'\"")
            try:
                v = float(raw)
                if not math.isfinite(v):
                    raise ValueError("non-finite")
                out[rn] = v
            except ValueError as exc:
                raise ValueError(f"Cannot parse reader weight for {rn!r}: {raw!r}") from exc
        else:
            out[rn] = df
    return out


def _extract_v1_stage_spec(v1_src: str) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "has_closeness": False,
        "priority_mode": "mass",
        "has_ramp": False,
        "ramp_start": 0.30,
        "ramp_width": 0.10,
        "ramp_scale": 0.10,
        "has_legacy_mix": False,
        "legacy_mix_weights": None,
    }
    if not v1_src.strip():
        return spec
    tree = ast.parse(v1_src)
    has_priority_mass_closeness = False
    order_args: list[str] = []
    ramp_expr_found = False
    ramp_parsed = False
    ramp_scale_found = False
    legacy_call_found = False
    legacy_blend_parsed = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
            rhs_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
            if tgt == "priority":
                if isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Mult):
                    names = {n.id for n in (node.value.left, node.value.right) if isinstance(n, ast.Name)}
                    if names == {"mass", "closeness"}:
                        has_priority_mass_closeness = True
                    else:
                        raise ValueError(f"Unsupported custom Stage-2 priority formula in v1_stage.py: priority = {rhs_src}")
                else:
                    raise ValueError(f"Unsupported custom Stage-2 priority formula in v1_stage.py: priority = {rhs_src}")
            elif tgt == "order" and isinstance(node.value, ast.Call):
                fn = node.value.func
                if isinstance(fn, ast.Attribute) and fn.attr == "argsort" and node.value.args:
                    order_args.append(ast.unparse(node.value.args[0]))
            elif tgt == "ramp":
                ramp_expr_found = True
                # Expect np.clip((fraction - start) / width, 0.0, 1.0)
                if isinstance(node.value, ast.Call) and len(node.value.args) == 3:
                    lo = _eval_const_float(node.value.args[1])
                    hi = _eval_const_float(node.value.args[2])
                    arg0 = node.value.args[0]
                    if (
                        lo == 0.0 and hi == 1.0
                        and isinstance(arg0, ast.BinOp) and isinstance(arg0.op, ast.Div)
                        and isinstance(arg0.left, ast.BinOp) and isinstance(arg0.left.op, ast.Sub)
                        and isinstance(arg0.left.left, ast.Name) and arg0.left.left.id == "fraction"
                    ):
                        start = _eval_const_float(arg0.left.right)
                        width = _eval_const_float(arg0.right)
                        if start is not None and width is not None and width > 0.0:
                            spec["has_ramp"] = True
                            spec["ramp_start"] = start
                            spec["ramp_width"] = width
                            ramp_parsed = True
                if not ramp_parsed:
                    raise ValueError(f"Unsupported custom Stage-2 ramp formula in v1_stage.py: ramp = {rhs_src}")
            elif tgt == "legacy" and isinstance(node.value, ast.Subscript):
                if "member_logp(" in rhs_src:
                    legacy_call_found = True
            elif tgt == "ll" and isinstance(node.value, ast.Call):
                fn = node.value.func
                if isinstance(fn, ast.Attribute) and fn.attr == "logaddexp" and len(node.value.args) == 2:
                    # Parse np.logaddexp(np.log(w_pb) + ll, np.log(w_leg) + legacy)
                    weights: dict[str, float] = {}
                    for arg in node.value.args:
                        if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
                            parts = (arg.left, arg.right)
                            var_n = next((p.id for p in parts if isinstance(p, ast.Name) and p.id in ("ll", "legacy")), None)
                            log_c = next((p for p in parts if isinstance(p, ast.Call) and isinstance(p.func, ast.Attribute) and p.func.attr == "log" and len(p.args) == 1), None)
                            if var_n and log_c:
                                wv = _eval_const_float(log_c.args[0])
                                if wv is not None and wv > 0.0:
                                    weights[var_n] = wv
                    if "ll" in weights and "legacy" in weights:
                        spec["has_legacy_mix"] = True
                        spec["legacy_mix_weights"] = (weights["ll"], weights["legacy"])
                        legacy_blend_parsed = True
                    elif "legacy" in rhs_src:
                        raise ValueError(f"Unsupported legacy logaddexp blend in v1_stage.py: ll = {rhs_src}")
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "delta" and isinstance(node.op, ast.Add):
            rhs_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
            if "ramp" in rhs_src:
                # Extract scalar multiplier in `<scale> * ramp[:, None] * evidence_delta`
                scale: float | None = None
                cur = node.value
                factors: list[ast.AST] = []
                while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Mult):
                    factors.append(cur.right)
                    cur = cur.left
                factors.append(cur)
                for fnode in factors:
                    fv = _eval_const_float(fnode)
                    if fv is not None:
                        scale = fv
                        break
                if scale is None:
                    raise ValueError(f"Cannot parse ramp scale in v1_stage.py: delta += {rhs_src}")
                spec["ramp_scale"] = scale
                ramp_scale_found = True

    if ramp_expr_found and not ramp_scale_found:
        # Allowed in minimal test stubs where only `ramp = ...` is written
        pass
    if legacy_call_found and not legacy_blend_parsed:
        raise ValueError("v1_stage.py computes legacy = member_logp(...) with an unsupported combination formula")

    if order_args:
        last_ord = order_args[-1].replace(" ", "")
        if last_ord == "-priority" and has_priority_mass_closeness:
            spec["has_closeness"] = True
            spec["priority_mode"] = "mass_closeness"
        elif last_ord == "-mass":
            spec["has_closeness"] = False
            spec["priority_mode"] = "mass"
        else:
            raise ValueError(f"Unsupported Stage-2 queue ordering in v1_stage.py: np.argsort({last_ord})")
    elif has_priority_mass_closeness:
        spec["has_closeness"] = True
        spec["priority_mode"] = "mass_closeness"

    return spec


def _extract_stage3_spec(orch_sources: list[str], mods: dict[str, str]) -> dict[str, Any]:
    full_orch = "\n\n".join(orch_sources)
    spec: dict[str, Any] = {
        "sibling_odds_weight": 0.0,
        "sibling_odds_clip": 3.0,
        "sibling_margin_thr": 0.8,
        "sibling_families": ("claude-", "gpt-", "gemini-"),
        "has_v1_palign": (
            "Aligned typographic filter probabilities" in full_orch
            or "P_final[_v1_sel_mask]" in full_orch
        ),
        "typo_mode": "joint",
        "joint_typo": False,
        "curly_chars": ("’",),
        "spaced_allowed": sorted(DEFAULT_SPACED_OK),
        "typo_spaced": False,
        "typo_curly": False,
        "typo_em": False,
        "fable_return_src": None,
    }

    # Check prefix_decisions.py for fable_return
    if "prefix_decisions.py" in mods and "def fable_return" in mods["prefix_decisions.py"]:
        spec["fable_return_src"] = mods["prefix_decisions.py"]

    found_adj = False
    found_typo_joint = False
    found_typo_seq = False

    for idx, src in enumerate(orch_sources):
        cleaned, _ = _clean_jupyter_source(src)
        try:
            tree = ast.parse(cleaned)
        except SyntaxError as exc:
            if "adjusted" in src or "fable_return" in src or "_SPACED_ALLOWED" in src:
                raise ValueError(f"SyntaxError in Stage-3 cell {idx}: {exc}") from exc
            continue
        env: dict[str, Any] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                fv = _eval_const_float(stmt.value, env)
                if fv is not None:
                    env[stmt.targets[0].id] = fv
            elif isinstance(stmt, ast.FunctionDef) and stmt.name == "fable_return":
                spec["fable_return_src"] = ast.unparse(stmt)

        for node in ast.walk(tree):
            # 1. Stage-3 sibling odds: adjusted[:, group] += <W> * np.clip(within - within.mean(...), -<C>, <C>)
            if (
                isinstance(node, ast.AugAssign)
                and isinstance(node.op, ast.Add)
                and isinstance(node.target, ast.Subscript)
                and isinstance(node.target.value, ast.Name)
                and node.target.value.id == "adjusted"
            ):
                found_adj = True
                rhs = node.value
                coef: float | None = None
                clip_v: float | None = None
                if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Mult):
                    c_l = _eval_const_float(rhs.left, env)
                    c_r = _eval_const_float(rhs.right, env)
                    clip_node = rhs.right if c_l is not None else (rhs.left if c_r is not None else None)
                    coef = c_l if c_l is not None else c_r
                    if isinstance(clip_node, ast.Call) and isinstance(clip_node.func, ast.Attribute) and clip_node.func.attr == "clip" and len(clip_node.args) >= 3:
                        lo_c = _eval_const_float(clip_node.args[1], env)
                        hi_c = _eval_const_float(clip_node.args[2], env)
                        if lo_c is not None and hi_c is not None and hi_c >= 0.0 and abs(lo_c + hi_c) < 1e-9:
                            clip_v = hi_c
                elif _eval_const_float(rhs, env) == 0.0:
                    coef = 0.0
                    clip_v = 3.0
                if coef is None or clip_v is None:
                    raise ValueError(f"Unsupported Stage-3 sibling odds expression in cell {idx}: {ast.unparse(node)}")
                spec["sibling_odds_weight"] = coef
                spec["sibling_odds_clip"] = clip_v
            elif (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "adjusted"
                    for t in node.targets
                )
            ):
                raise ValueError(f"Unsupported Stage-3 sibling odds assignment in cell {idx}: {ast.unparse(node)}")

            # 2. Sibling families loop: for prefix in ('claude-', 'gpt-', 'gemini-'):
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "prefix":
                if isinstance(node.iter, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.iter.elts):
                    fams = tuple(e.value for e in node.iter.elts)
                    if fams:
                        spec["sibling_families"] = fams

            # 3. Sibling margin threshold: (top[:, -1] - top[:, -2]) < <thr>
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Lt, ast.LtE)) and len(node.comparators) == 1:
                lhs_s = ast.unparse(node.left).replace(" ", "")
                if "top[:,-1]-top[:,-2]" in lhs_s:
                    thr = _eval_const_float(node.comparators[0], env)
                    if thr is None:
                        raise ValueError(f"Cannot parse Stage-3 sibling margin threshold in cell {idx}: {ast.unparse(node)}")
                    spec["sibling_margin_thr"] = thr

            # 4. _SPACED_ALLOWED set
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "_SPACED_ALLOWED":
                if isinstance(node.value, (ast.Set, ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.value.elts):
                    spec["spaced_allowed"] = sorted(e.value for e in node.value.elts)
                    spec["typo_spaced"] = True

            # 5. Curly character set & joint vs sequential typographic filter
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                nm = node.targets[0].id
                if nm == "_masked":
                    found_typo_joint = True
                elif nm == "_has_spaced":
                    spec["typo_spaced"] = True
                elif nm == "_has_em":
                    spec["typo_em"] = True
                elif nm == "_has_curly":
                    spec["typo_curly"] = True
                    # Parse `any(c in _t for c in ('’', '‘', '“', '”'))`
                    if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "any" and node.value.args:
                        gen = node.value.args[0]
                        if isinstance(gen, ast.GeneratorExp) and gen.generators:
                            it = gen.generators[0].iter
                            if isinstance(it, (ast.Tuple, ast.List, ast.Set)) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in it.elts):
                                spec["curly_chars"] = tuple(e.value for e in it.elts)
                                spec["joint_typo"] = len(spec["curly_chars"]) > 1

        # Detect sequential typographic rules (as in 0.720)
        if not found_typo_joint:
            if "' — '" in src or '" — "' in src:
                spec["typo_spaced"] = True
                found_typo_seq = True
            if "'’'" in src or '"’"' in src:
                spec["typo_curly"] = True
                found_typo_seq = True
            if "'—'" in src or '"—"' in src:
                spec["typo_em"] = True
                found_typo_seq = True

    if found_typo_joint:
        spec["typo_mode"] = "joint"
    elif found_typo_seq:
        spec["typo_mode"] = "sequential"
    else:
        spec["typo_mode"] = "none"

    if not found_adj:
        spec["sibling_odds_weight"] = 0.0

    return spec


def inspect_bundle_source(bundle: dict[str, Any], workdir: Path) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    entry: Path = bundle["entry"]
    bdir: Path = bundle["bundle_dir"]
    mods: dict[str, str] = {}
    orch_sources: list[str] = []

    # 1. Auto-load sibling .py modules from bundle_dir (supports plain .py and dir bundles)
    for sib in sorted(bdir.iterdir()):
        if not sib.is_file() or sib.suffix.lower() != ".py":
            continue
        if sib.name.startswith(".") or sib.name.startswith("test_"):
            continue
        body = sib.read_text(encoding="utf-8")
        (workdir / sib.name).write_text(body, encoding="utf-8")
        mods[sib.name] = body

    # 2. Extract entry cells / script; %%writefile cells override sibling files with the same name
    if entry.suffix.lower() == ".ipynb":
        cells = [
            "".join(c.get("source", []))
            for c in json.loads(entry.read_text(encoding="utf-8")).get("cells", [])
            if c.get("cell_type") == "code"
        ]
        for src in cells:
            lines = src.splitlines()
            first = next((ln.strip() for ln in lines if ln.strip()), "")
            if first.startswith("%%writefile"):
                fn, body = Path(first.split()[-1]).name, "\n".join(lines[1:])
                (workdir / fn).write_text(body, encoding="utf-8")
                mods[fn] = body
            else:
                orch_sources.append(src)
        all_code = "\n\n".join(cells)
    else:
        entry_code = entry.read_text(encoding="utf-8")
        (workdir / entry.name).write_text(entry_code, encoding="utf-8")
        mods[entry.name] = entry_code
        orch_sources.append(entry_code)
        # Include any non-library sibling scripts that might invoke v1_stage or Stage 3
        for nm, body in mods.items():
            if nm != entry.name and nm not in ("v1_stage.py", "v1_token_features.py", "pngy_residual.py", "sibling_gate.py", "prefix_decisions.py"):
                orch_sources.append(body)
        all_code = "\n\n".join([entry_code, *[b for k, b in mods.items() if k != entry.name]])

    # 3. Validate v1_token_features.py contract (NEVER silently overwrite custom modifications)
    v1_tf_status = "absent_using_official_pb115_adapter"
    if "v1_token_features.py" in mods:
        tf_sha = hashlib.sha256(mods["v1_token_features.py"].replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()
        if tf_sha != OFFICIAL_V1_TOKEN_FEATURES_SHA256:
            raise ValueError(
                "Unsupported custom modification to v1_token_features.py "
                f"(sha256={tf_sha[:16]} != official {OFFICIAL_V1_TOKEN_FEATURES_SHA256[:16]}): "
                "CPU confirmation has no raw GPU per-token score .npz; refusing to silently overwrite."
            )
        v1_tf_status = "official_pb115_sha_verified"

    # 4. Extract ll_model from embedded JSON or sibling ll_model.json
    ll_model = next(
        (
            json.JSONDecoder().raw_decode(all_code[idx:])[0]
            for mk in ('{"format": "ntl-v1-ll-model-1"', '{"format":"ntl-v1-ll-model-1"')
            if (idx := all_code.find(mk)) >= 0
        ),
        None,
    )
    if ll_model is None:
        ll_json = bdir / "ll_model.json"
        if ll_json.is_file():
            obj = json.loads(ll_json.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and obj.get("format") == "ntl-v1-ll-model-1":
                ll_model = obj

    cli_defaults = _parse_module_arg_defaults(mods)
    cli_params = _extract_cli_float_args(orch_sources, cli_defaults)
    weights = _extract_reader_weights(all_code)
    v1_spec = _extract_v1_stage_spec(mods.get("v1_stage.py", ""))
    s3_spec = _extract_stage3_spec(orch_sources, mods)

    meta = bundle.get("metadata") or {}
    has_excl = "sibling_gate.py" in mods and "def exclusion_readout" in mods["sibling_gate.py"]
    risks = [
        r for ok, r in (
            (meta.get("enable_internet") is True, "internet_enabled_in_metadata"),
            (has_excl, "transductive_mutual_exclusion_graph"),
            ("sibling_logits.npz" in all_code or "sem_runtime" in all_code, "external_runtime_payload_dependency"),
        ) if ok
    ]

    return {
        "mods": mods,
        "reader_weights": weights,
        "ll_model": ll_model,
        "static_risks": risks,
        "has_exclusion": has_excl,
        "v1_token_features_status": v1_tf_status,
        **cli_params,
        **v1_spec,
        **s3_spec,
        "source_counts": {k: len(meta.get(k) or []) for k in ("dataset_sources", "kernel_sources", "model_sources")},
    }


def recover_folds_unsupervised_kl(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, int]:
    """Label-free verification helper: recover held-out fold per prompt via 3-reader KL-from-others (zero `y` usage)."""
    import numpy as np
    import pandas as pd

    train = pd.read_csv(data_root / "official" / "train.csv", dtype={"id": str})
    pgroups = train.groupby("prompt_id").indices
    oof_dir = data_root / "kaushik-honest-oof-l24"
    kl_sum = np.zeros((5, len(train)), dtype=np.float64)
    for rn in ("q14v5", "q8v5", "ll8v5"):
        lp = np.load(oof_dir / f"oof_dump_{rn}.npz", allow_pickle=True)["lp"].astype(np.float64)
        probs = np.exp(lp)
        for k in range(5):
            others = np.delete(probs, k, axis=0).mean(axis=0)
            kl_sum[k] += (others * (np.log(np.clip(others, 1e-12, 1.0)) - lp[k])).sum(axis=1)
    return {p: int(kl_sum[:, ix].mean(1).argmax()) for p, ix in pgroups.items()}


def load_verified_dataset(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    train = pd.read_csv(data_root / "official" / "train.csv", dtype={"id": str})
    labels = sorted(train["model"].unique().tolist())
    if len(labels) != 18 or train["prompt_id"].nunique() != 150:
        raise ValueError(f"Unexpected train geometry: classes={len(labels)}, prompts={train['prompt_id'].nunique()}")
    l2i = {l: i for i, l in enumerate(labels)}
    y, ids = train["model"].map(l2i).to_numpy(np.int64), train["id"].tolist()

    # Deterministic, label-free fold assignment from frozen upstream 150-prompt split table (NEVER uses `y`)
    missing_prompts = sorted(set(train["prompt_id"].unique()) - set(KAUSHIK_L24_PROMPT_FOLDS))
    if missing_prompts:
        raise ValueError(f"Unknown prompt_ids missing from frozen KAUSHIK_L24_PROMPT_FOLDS: {missing_prompts[:5]}")
    fold_arr = train["prompt_id"].map(KAUSHIK_L24_PROMPT_FOLDS).to_numpy(np.int64)

    readers: dict[str, Any] = {}
    oof_dir, pb_dir = data_root / "kaushik-honest-oof-l24", data_root / "lumibee-prefixb-full-115"
    row_idx = np.arange(len(ids))
    for rn in ("q14v5", "q8v5", "ll8v5"):
        z = np.load(oof_dir / f"oof_dump_{rn}.npz", allow_pickle=True)
        if int(z["folds_done"]) != 5:
            raise ValueError(f"Incomplete {rn} OOF dump: folds_done={int(z['folds_done'])}")
        if z["ids"].astype(str).tolist() != ids or z["labels"].astype(str).tolist() != labels:
            raise ValueError(f"ID/label mismatch in {rn} OOF dump")
        lp = z["lp"].astype(np.float64)
        if lp.shape != (5, len(ids), 18) or not np.isfinite(lp).all():
            raise ValueError(f"Corrupt/non-finite {rn} OOF tensor: {lp.shape}")
        # For Fold 4 rows, fold_arr == 4, so strictly adapter k=4 (trained on Folds 0..3 only) is read
        readers[rn] = lp[fold_arr, row_idx]

    if json.loads((pb_dir / "spec.json").read_text(encoding="utf-8")).get("format") != "ntl-prefixb-115-v1":
        raise ValueError("Unexpected PB-115 spec format")
    pb_f = pd.read_csv(pb_dir / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    pb_g = pd.read_csv(pb_dir / "glm53_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    pb_p = pd.read_parquet(pb_dir / "paired_token_features.parquet").loc[ids]
    if not (len(pb_f) == len(pb_g) == len(pb_p) == len(ids)):
        raise ValueError("PB-115 row count mismatch against official train.csv")
    return {
        "train": train,
        "labels": labels,
        "l2i": l2i,
        "y": y,
        "ids": ids,
        "texts": train["text"].fillna("").astype(str).tolist(),
        "fold_arr": fold_arr,
        "readers": readers,
        "pb_dir": pb_dir,
        "pb_flash": pb_f,
        "pb_glm53": pb_g,
    }


def _refit_legacy_54d_logp(
    v1_stage: Any,
    ll_model: dict[str, Any],
    ftr: dict[str, Any],
    tr_ids: list[str],
    tr_labels: Any,
    fte: dict[str, Any],
    ev_ids: list[str],
    labels: list[str],
) -> Any:
    """Strictly refit the 54-dim logistic legacy head on `tr_ids` only (zero Fold-4 / eval leakage)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if not hasattr(v1_stage, "build_54_matrix") or not hasattr(v1_stage, "member_logp"):
        raise ValueError("leaked_embedded_head: v1_stage missing build_54_matrix/member_logp for fold-local legacy refit")
    for req_key in ("features", "diff_features", "C"):
        if req_key not in ll_model:
            raise ValueError(f"leaked_embedded_head: ll_model missing {req_key!r}; refusing embedded prefit weights")
    try:
        c_val = float(ll_model["C"])
        if not math.isfinite(c_val) or c_val <= 0.0:
            raise ValueError("invalid C")
        X_tr54 = v1_stage.build_54_matrix(ftr, tr_ids, ll_model["features"], ll_model["diff_features"])
    except Exception as exc:
        raise ValueError(f"leaked_embedded_head: cannot construct 54-dim training matrix for fold-local legacy refit: {exc}") from exc

    sc54 = StandardScaler().fit(X_tr54)
    lr54 = LogisticRegression(C=c_val, max_iter=2000).fit(sc54.transform(X_tr54), tr_labels)
    fold_classes = lr54.classes_.tolist()
    if set(fold_classes) != set(labels):
        raise ValueError("leaked_embedded_head: fold-local legacy refit missing classes")
    fold_model = {
        "format": ll_model.get("format", "ntl-v1-ll-model-1"),
        "features": ll_model["features"],
        "diff_features": ll_model["diff_features"],
        "mean": sc54.mean_.tolist(),
        "scale": sc54.scale_.tolist(),
        "coef": lr54.coef_.tolist(),
        "intercept": lr54.intercept_.tolist(),
        "classes": fold_classes,
        "C": c_val,
        "W": ll_model.get("W", 1.5),
        "train_rows": int(len(tr_ids)),
    }
    return v1_stage.member_logp(fold_model, fte, ev_ids)[:, [fold_classes.index(c) for c in labels]]


def _build_fable_return_fn(fable_return_src: str | None) -> Any:
    import numpy as np

    if fable_return_src:
        ns: dict[str, Any] = {"np": np}
        exec(compile(fable_return_src, "<candidate_fable_return>", "exec"), ns)
        fn = ns.get("fable_return")
        if callable(fn):
            return fn

    def _default_fable_return(base: Any, post: Any, labels: list[str]) -> Any:
        glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
        return np.isin(base.argmax(1), glm) & (~np.isin(post.argmax(1), glm))

    return _default_fable_return


def _fit_bundle_evaluator(bundle: dict[str, Any], ds: dict[str, Any], eval_folds: tuple[int, ...], td_p: Path):
    import numpy as np
    from scipy.special import log_softmax
    from sklearn.metrics import balanced_accuracy_score

    if eval_folds not in (DEV_FOLDS, (CONFIRM_FOLD,)):
        raise ValueError(f"Unsupported eval_folds {eval_folds!r}; expected DEV_FOLDS {DEV_FOLDS} or ({CONFIRM_FOLD},)")

    warnings.filterwarnings("ignore")
    train, labels, l2i, y, ids, texts, fold_arr = ds["train"], ds["labels"], ds["l2i"], ds["y"], ds["ids"], ds["texts"], ds["fold_arr"]
    info = inspect_bundle_source(bundle, td_p)
    if "v1_stage.py" not in info["mods"] or "pngy_residual.py" not in info["mods"] or info["ll_model"] is None:
        raise ValueError(f"Bundle {bundle['entry'].name} missing executable v1_stage.py / pngy_residual.py / ll_model")

    # Safe PB-115 precomputed adapter: only written because inspect_bundle_source verified official SHA-256 or absence
    (td_p / "v1_token_features.py").write_text(
        f"import pandas as pd\n_DF = pd.read_parquet({str(ds['pb_dir'] / 'paired_token_features.parquet')!r})\n"
        f"def extract_paired_score_features(a, b): return _DF\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(td_p))
    for m in ("v1_stage", "v1_token_features", "pngy_residual", "sibling_gate", "prefix_decisions"):
        sys.modules.pop(m, None)
    try:
        import pngy_residual
        import v1_stage

        sg = __import__("sibling_gate") if info["has_exclusion"] else None
        fable_return_fn = _build_fable_return_fn(info.get("fable_return_src"))
        w = info["reader_weights"]
        lp_s1 = log_softmax(sum(w[k] * ds["readers"][k] for k in ("q14v5", "q8v5", "ll8v5")) / (sum(w.values()) or 1.0), axis=1)

        # Strict fold-isolated training splits:
        # - confirm: ONLY Fold 4 evaluated, trained strictly on Folds 0..3 (ZERO Folds 0..3 rows in eval batches!)
        # - dev: Folds 0..3 evaluated via 4-fold prompt CV strictly within Folds 0..3 (ZERO Fold 4 rows!)
        split_jobs = (
            [((CONFIRM_FOLD,), DEV_FOLDS)]
            if eval_folds == (CONFIRM_FOLD,)
            else [((f,), tuple(k for k in DEV_FOLDS if k != f)) for f in DEV_FOLDS]
        )
        ll18_all = np.zeros((len(ids), 18), np.float64)
        llm3_all = np.zeros((len(ids), 18), np.float64)
        res_models: dict[int, Any] = {}
        legacy_head_mode = "none"

        for ev_fs, tr_fs in split_jobs:
            tr_idx = np.flatnonzero(np.isin(fold_arr, tr_fs))
            ev_idx = np.flatnonzero(np.isin(fold_arr, ev_fs))
            if np.any(fold_arr[tr_idx] == CONFIRM_FOLD):
                raise AssertionError("Leakage guard triggered: Fold 4 entered training split")
            tr_csv = td_p / f"tr_{'_'.join(map(str, ev_fs))}.csv"
            train.iloc[tr_idx].to_csv(tr_csv, index=False)
            tr_ids = [ids[i] for i in tr_idx]
            ev_ids = [ids[i] for i in ev_idx]
            fte = {"flash": ds["pb_flash"].loc[ev_ids], "glm53": ds["pb_glm53"].loc[ev_ids]}
            ll18, llm3 = v1_stage.fit_and_predict_pb115(str(ds["pb_dir"]), str(tr_csv), fte, ev_ids, None, None, labels)
            if info["has_legacy_mix"]:
                ftr = {"flash": ds["pb_flash"].loc[tr_ids], "glm53": ds["pb_glm53"].loc[tr_ids]}
                leg = _refit_legacy_54d_logp(
                    v1_stage, info["ll_model"], ftr, tr_ids, train.iloc[tr_idx]["model"].to_numpy(), fte, ev_ids, labels
                )
                w_pb, w_leg = info["legacy_mix_weights"] or (0.75, 0.25)
                ll18 = np.logaddexp(np.log(w_pb) + ll18, np.log(w_leg) + leg)
                legacy_head_mode = f"fold_refit_54d_lr_zero_leakage({w_pb:.2f}/{w_leg:.2f})"
            ll18_all[ev_idx], llm3_all[ev_idx] = ll18, llm3
            rm = pngy_residual.Residual(labels).fit(train.iloc[tr_idx]["text"].fillna("").astype(str), train.iloc[tr_idx]["model"])
            for f in ev_fs:
                res_models[f] = rm

        lex_cache: dict[int | None, Any] = {}
        if sg is not None:
            ref_keys: tuple[int | None, ...] = (CONFIRM_FOLD,) if eval_folds == (CONFIRM_FOLD,) else (*eval_folds, None)
            for rf in ref_keys:
                ref_m = (fold_arr != CONFIRM_FOLD) if (rf is None or rf == CONFIRM_FOLD) else ((fold_arr != rf) & (fold_arr != CONFIRM_FOLD))
                _, lex_cache[rf] = sg.lex_repr([texts[i] for i in np.flatnonzero(ref_m)], texts)
    finally:
        if str(td_p) in sys.path:
            sys.path.remove(str(td_p))

    glm_idx = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    fam_arr = np.asarray([l.split("-")[0] for l in labels])
    spaced_ok = frozenset(info["spaced_allowed"])
    spaced_no = np.array([l not in spaced_ok for l in labels])
    no_curly = np.array([l.startswith("claude-") or l.startswith("glm-") for l in labels])
    no_gem = np.array([l.startswith("gemini-") for l in labels])
    eff_w = float(info["w_override"]) if float(info["w_override"]) > 0.0 else float(info["ll_model"]["W"])
    sibling_w = float(info["sibling_odds_weight"])
    sibling_clip = float(info["sibling_odds_clip"])
    sibling_thr = float(info["sibling_margin_thr"])
    sibling_fams = tuple(info["sibling_families"])
    curly_chars = tuple(info["curly_chars"])

    def _run_batch(g_idx: np.ndarray, ref_fold: int | None) -> np.ndarray:
        if eval_folds == (CONFIRM_FOLD,) and not np.all(fold_arr[g_idx] == CONFIRM_FOLD):
            raise AssertionError("Confirm batch isolation violated: non-Fold-4 row entered confirm batch")
        tr_m = (fold_arr != CONFIRM_FOLD) if (ref_fold is None or ref_fold == CONFIRM_FOLD) else ((fold_arr != ref_fold) & (fold_arr != CONFIRM_FOLD))
        P, Q = np.exp(lp_s1[g_idx]), np.exp(lp_s1[g_idx])
        marg = np.clip(P.mean(0), 1e-6, None)
        marg /= marg.sum()
        prior = np.bincount(y[tr_m], minlength=18).astype(np.float64) + 1.0
        prior /= prior.sum()
        tgt = np.clip((1.0 - info["sinkhorn_mix"]) * marg + info["sinkhorn_mix"] * prior, 1e-6, None)
        tgt /= tgt.sum()
        for _ in range(100):
            Q *= (len(Q) * tgt[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
            Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
        zl = log_softmax((1.0 - info["sinkhorn"]) * np.log(P + 1e-12) + info["sinkhorn"] * np.log(Q + 1e-12), axis=1)
        prob = np.exp(zl)
        mass = prob[:, glm_idx].sum(1)
        if info["has_closeness"]:
            bg, ng = prob[:, glm_idx].max(1), np.ones(18, bool)
            ng[glm_idx] = False
            rv = np.maximum(prob[:, glm_idx].min(1), prob[:, ng].max(1))
            order = np.argsort(-(mass * np.minimum(bg, rv) / np.maximum(bg, rv)), kind="stable")
        else:
            order = np.argsort(-mass, kind="stable")
        sel = np.sort(order[: max(1, min(len(g_idx), int(len(g_idx) * info["max_cover"])))])
        sel_g = g_idx[sel]

        # Zero-leakage fold-local entropy_ref computed strictly on training split `tr_m` (never embedded train_rows=2699 scalar)
        fold_h_ref = float(v1_stage.entropy(lp_s1[tr_m]))
        delta, cal = v1_stage.compute_hybrid_delta(
            zl,
            ll18_all[sel_g],
            labels,
            eff_w,
            fold_h_ref,
            hybrid_alpha=info["hybrid_alpha"],
            marg_w=info["marg_w"],
            marg_href=info["marg_href"],
            ll_m3_override=llm3_all[sel_g],
        )
        if info["has_ramp"]:
            pos = np.empty(len(g_idx), int)
            pos[order] = np.arange(len(g_idx))
            ramp = np.clip((pos[sel] / len(g_idx) - info["ramp_start"]) / info["ramp_width"], 0.0, 1.0)
            if np.any(ramp):
                delta = delta + info["ramp_scale"] * ramp[:, None] * (cal["w3"] * llm3_all[sel_g] - cal["w18"] * ll18_all[sel_g])
        zl_post = zl.copy()
        zl_post[sel] = zl[sel] + delta

        b_texts = [texts[i] for i in g_idx]
        if ref_fold is not None:
            refined_lp = res_models[ref_fold].predict_log_probability(zl, b_texts)
        else:
            refined_lp = np.empty_like(zl)
            for f_u in np.unique(fold_arr[g_idx]):
                m_f = np.flatnonzero(fold_arr[g_idx] == f_u)
                refined_lp[m_f] = res_models[int(f_u)].predict_log_probability(zl[m_f], [b_texts[j] for j in m_f])

        ref_p = np.asarray(labels)[refined_lp.argmax(1)]
        cur_p = np.asarray(labels)[zl_post.argmax(1)]
        protect = np.asarray(fable_return_fn(zl, zl_post, labels), dtype=bool)
        v1_m = np.isin(cur_p, ["glm-5.3", "glm-5.3-flash"]) | protect

        if sibling_w != 0.0:
            adj, dpost = refined_lp.copy(), zl_post - zl
            for pref in sibling_fams:
                grp = np.flatnonzero([l.startswith(pref) for l in labels])
                if len(grp) == 0:
                    continue
                wth = dpost[:, grp]
                adj[:, grp] += sibling_w * np.clip(wth - wth.mean(1, keepdims=True), -sibling_clip, sibling_clip)
            top = np.sort(refined_lp, axis=1)
            keep = (fam_arr[refined_lp.argmax(1)] == fam_arr[adj.argmax(1)]) & ((top[:, -1] - top[:, -2]) < sibling_thr)
            ref_p[keep] = np.asarray(labels)[adj.argmax(1)[keep]]

        cur_p = np.where(v1_m, cur_p, ref_p)
        Pf = np.exp(refined_lp - refined_lp.max(1, keepdims=True))
        Pf /= Pf.sum(1, keepdims=True)
        if info["has_v1_palign"]:
            pp = np.exp(zl_post - zl_post.max(1, keepdims=True))
            pp /= pp.sum(1, keepdims=True)
            Pf[sel] = pp[sel]

        if info["typo_mode"] == "joint":
            for i_, t_ in enumerate(b_texts):
                hs = info["typo_spaced"] and (" — " in t_)
                hc = info["typo_curly"] and any(c in t_ for c in curly_chars)
                he = info["typo_em"] and ("—" in t_)
                if (hs and cur_p[i_] not in spaced_ok) or (hc and (cur_p[i_].startswith("claude-") or cur_p[i_].startswith("glm-"))) or (he and cur_p[i_].startswith("gemini-")):
                    mk = Pf[i_].copy()
                    if hs:
                        mk[spaced_no] = 0.0
                    if hc:
                        mk[no_curly] = 0.0
                    if he:
                        mk[no_gem] = 0.0
                    if mk.sum() > 0:
                        Pf[i_] = mk / mk.sum()
                        cur_p[i_] = labels[Pf[i_].argmax()]
                    else:
                        if hs and cur_p[i_] not in spaced_ok:
                            Pf[i_, spaced_no] = 0.0
                        elif hc and (cur_p[i_].startswith("claude-") or cur_p[i_].startswith("glm-")):
                            Pf[i_, no_curly] = 0.0
                        elif he and cur_p[i_].startswith("gemini-"):
                            Pf[i_, no_gem] = 0.0
                        if Pf[i_].sum() > 0:
                            Pf[i_] /= Pf[i_].sum()
                            cur_p[i_] = labels[Pf[i_].argmax()]
        elif info["typo_mode"] == "sequential":
            for i_, t_ in enumerate(b_texts):
                if info["typo_spaced"] and (" — " in t_) and cur_p[i_] not in spaced_ok:
                    Pf[i_, spaced_no] = 0.0
                    if Pf[i_].sum() > 0:
                        Pf[i_] /= Pf[i_].sum()
                        cur_p[i_] = labels[Pf[i_].argmax()]
                if info["typo_curly"] and any(c in t_ for c in curly_chars) and (cur_p[i_].startswith("claude-") or cur_p[i_].startswith("glm-")):
                    Pf[i_, no_curly] = 0.0
                    if Pf[i_].sum() > 0:
                        Pf[i_] /= Pf[i_].sum()
                        cur_p[i_] = labels[Pf[i_].argmax()]
                if info["typo_em"] and ("—" in t_) and cur_p[i_].startswith("gemini-"):
                    Pf[i_, no_gem] = 0.0
                    if Pf[i_].sum() > 0:
                        Pf[i_] /= Pf[i_].sum()
                        cur_p[i_] = labels[Pf[i_].argmax()]

        if sg is not None and len(g_idx) >= 2:
            _, first, counts = np.unique([t.strip() for t in b_texts], return_index=True, return_counts=True)
            uk = first[counts == 1]
            if len(uk) >= 2:
                q_sub = [m[g_idx[uk]] for m in lex_cache[ref_fold]]
                G = sg.evidence_graph(sg.link_matrix(q_sub, sg.LINK_PARAMS))
                if G.nnz:
                    lp_c = np.log(np.maximum(Pf, 1e-15))
                    bi = np.asarray([l2i[p] for p in cur_p])
                    sc = sg.parent_unary(lp_c, lp_c, bi, bi, labels, b_texts, v1_m)
                    cur_p = cur_p.copy()
                    cur_p[uk] = np.asarray(labels)[sg.competition(sc[uk], G, sg.COLLISION_CONFIG[0], sg.COLLISION_CONFIG[1])]
        return np.array([l2i[p] for p in cur_p], dtype=np.int64)

    ev_all = np.flatnonzero(np.isin(fold_arr, eval_folds))
    full_p, full_fb, uniqs = np.full(len(ids), -1, np.int64), {}, []
    for f in eval_folds:
        ev = np.flatnonzero(fold_arr == f)
        pr = _run_batch(ev, f)
        full_p[ev] = pr
        full_fb[str(f)] = round(float(balanced_accuracy_score(y[ev], pr)), 6)
        uniqs.extend(train.iloc[ev].assign(pred=pr).groupby("prompt_id")["pred"].nunique().tolist())
    full_ba = round(float(balanced_accuracy_score(y[ev_all], full_p[ev_all])), 6)
    mean_uniq = round(float(np.mean(uniqs)), 4)

    def _eval_seeds(seeds: tuple[int, ...], prev: dict[str, Any] | None = None) -> dict[str, Any]:
        sp_s = dict(prev["sparse_k1_4_by_seed"]) if prev else {}
        k1_s = dict(prev["singleton_k1_by_seed"]) if prev else {}
        mx_s = dict(prev["mixed_753053_by_seed"]) if prev else {}
        f_by_seed: dict[str, dict[str, float]] = {
            str(f): dict(prev["sparse_by_fold_by_seed"][str(f)]) if (prev and "sparse_by_fold_by_seed" in prev) else {}
            for f in eval_folds
        }
        mixed_ref_fold: int | None = CONFIRM_FOLD if eval_folds == (CONFIRM_FOLD,) else None
        for sd in seeds:
            sd_key = str(sd)
            if sd_key in sp_s and all(sd_key in f_by_seed[str(f)] for f in eval_folds):
                continue
            rng = np.random.default_rng(sd)
            sp_p = np.full(len(ids), -1, np.int64)
            k1_p = np.full(len(ids), -1, np.int64)
            mx_p = np.full(len(ids), -1, np.int64)
            for f in eval_folds:
                ev = np.flatnonzero(fold_arr == f)
                sp_bs: list[list[int]] = [[] for _ in SPARSE_PLAN]
                k1_bs: list[list[int]] = [[] for _ in range(18)]
                for ix in train.iloc[ev].groupby("prompt_id").indices.values():
                    perm, cur = rng.permutation(ev[ix]), 0
                    for bi, ksz in enumerate(SPARSE_PLAN):
                        sp_bs[bi].extend(perm[cur : cur + ksz].tolist())
                        cur += ksz
                    for bi, gi in enumerate(perm):
                        k1_bs[bi].append(int(gi))
                for b in sp_bs:
                    if b:
                        ba = np.array(b, np.int64)
                        sp_p[ba] = _run_batch(ba, f)
                for b in k1_bs:
                    if b:
                        ba = np.array(b, np.int64)
                        k1_p[ba] = _run_batch(ba, f)
                f_by_seed[str(f)][sd_key] = float(balanced_accuracy_score(y[ev], sp_p[ev]))
            sp_s[sd_key] = round(float(balanced_accuracy_score(y[ev_all], sp_p[ev_all])), 6)
            k1_s[sd_key] = round(float(balanced_accuracy_score(y[ev_all], k1_p[ev_all])), 6)

            # Mixed (#753053): strictly within `ev_all` (in confirm mode, ONLY Fold 4's 30 prompts / 540 rows;
            # ZERO Folds 0..3 rows ever enter confirm batches!)
            pool = ev_all
            plist = sorted(train.iloc[pool]["prompt_id"].unique().tolist())
            ks = rng.permutation([MIXED_K_CYCLE[i % len(MIXED_K_CYCLE)] for i in range(len(plist))])
            pidx, b0, b1 = train.iloc[pool].groupby("prompt_id").indices, [], []
            for pid, k0 in zip(plist, ks):
                perm = rng.permutation(pool[pidx[pid]])
                b0.extend(perm[:k0].tolist())
                b1.extend(perm[k0:].tolist())
            for b in (b0, b1):
                ba = np.array(b, np.int64)
                mx_p[ba] = _run_batch(ba, mixed_ref_fold)
            mx_s[sd_key] = round(float(balanced_accuracy_score(y[ev_all], mx_p[ev_all])), 6)

        sfm = {
            str(f): round(float(np.mean([f_by_seed[str(f)][str(sd)] for sd in seeds])), 6)
            for f in eval_folds
        }
        return {
            "full_k18": full_ba,
            "full_by_fold": full_fb,
            "mean_uniq_pred_per_prompt_k18": mean_uniq,
            "sparse_k1_4_by_seed": sp_s,
            "singleton_k1_by_seed": k1_s,
            "mixed_753053_by_seed": mx_s,
            "sparse_by_fold_by_seed": f_by_seed,
            "sparse_by_fold_mean": sfm,
            "static_risks": info["static_risks"],
            "source_counts": info["source_counts"],
            "params": {
                **{
                    k: info[k]
                    for k in (
                        "reader_weights", "hybrid_alpha", "max_cover", "sinkhorn", "sinkhorn_mix",
                        "w_override", "marg_w", "marg_href", "has_closeness", "priority_mode",
                        "has_ramp", "ramp_start", "ramp_width", "ramp_scale",
                        "has_legacy_mix", "legacy_mix_weights", "sibling_odds_weight",
                        "sibling_odds_clip", "sibling_margin_thr", "has_v1_palign",
                        "typo_mode", "joint_typo", "has_exclusion", "v1_token_features_status",
                    )
                },
                "legacy_head_mode": legacy_head_mode,
                "entropy_ref_mode": "fold_train_s1_oof_entropy",
                "embedded_entropy_ref_ignored": info["ll_model"].get("entropy_ref"),
            },
        }

    return _eval_seeds


def _stats(vals: list[float]) -> dict[str, float]:
    m = sum(vals) / len(vals)
    return {"mean": round(m, 6), "std": round((sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5, 6), "min": round(min(vals), 6), "max": round(max(vals), 6)}


def should_expand_seeds(cand: dict[str, Any], anchor: dict[str, Any], threshold: float = 0.005) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for k in ("sparse_k1_4_by_seed", "mixed_753053_by_seed"):
        ds = [cand[k][s] - anchor[k][s] for s in cand[k]]
        if abs(sum(ds) / len(ds)) >= threshold:
            reasons.append(f"{k}:|delta|={abs(sum(ds)/len(ds)):.4f}>={threshold}")
        if any(d > 1e-9 for d in ds) and any(d < -1e-9 for d in ds):
            reasons.append(f"{k}:seed_sign_disagreement")
    if abs(cand["full_k18"] - anchor["full_k18"]) >= threshold:
        reasons.append(f"full_k18:|delta|={abs(cand['full_k18']-anchor['full_k18']):.4f}>={threshold}")
    fds = [cand["sparse_by_fold_mean"][f] - anchor["sparse_by_fold_mean"][f] for f in cand["sparse_by_fold_mean"]]
    if len(fds) > 1 and any(d > 1e-9 for d in fds) and any(d < -1e-9 for d in fds):
        reasons.append("fold_sign_disagreement")
    return bool(reasons), reasons


def judge_advisory(cand: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    sp_c, sp_a = list(cand["sparse_k1_4_by_seed"].values()), list(anchor["sparse_k1_4_by_seed"].values())
    k1_c, k1_a = list(cand["singleton_k1_by_seed"].values()), list(anchor["singleton_k1_by_seed"].values())
    mx_c, mx_a = list(cand["mixed_753053_by_seed"].values()), list(anchor["mixed_753053_by_seed"].values())
    sp_d, mx_d = [c - a for c, a in zip(sp_c, sp_a)], [c - a for c, a in zip(mx_c, mx_a)]
    d_full = round(cand["full_k18"] - anchor["full_k18"], 6)
    d_sp = round(sum(sp_d) / len(sp_d), 6)
    d_k1 = round((sum(k1_c) - sum(k1_a)) / len(k1_c), 6)
    d_mx = round(sum(mx_d) / len(mx_d), 6)
    infl_c = round(cand["full_k18"] - sum(sp_c) / len(sp_c), 6)
    infl_a = round(anchor["full_k18"] - sum(sp_a) / len(sp_a), 6)
    ex_infl = round(infl_c - infl_a, 6)
    pos, neg = sum(1 for d in sp_d if d > 1e-9), sum(1 for d in sp_d if d < -1e-9)
    warns = [
        msg for cond, msg in (
            (d_sp < -0.003, f"sparse_k1_4_regression ({d_sp:+.4f} < -0.003 vs 0.729)"),
            (d_mx < -0.003, f"mixed_753053_regression ({d_mx:+.4f} < -0.003 vs 0.729)"),
            (d_k1 < -0.003, f"singleton_k1_regression ({d_k1:+.4f} < -0.003 vs 0.729)"),
            (infl_c > 0.025 or ex_infl > 0.020, f"bijection_inflation_collapse (Full-Sparse={infl_c:+.4f}, excess={ex_infl:+.4f})"),
            (cand["mean_uniq_pred_per_prompt_k18"] > 14.5, f"bijection_overdispersion (uniq_pred/prompt={cand['mean_uniq_pred_per_prompt_k18']:.2f} > 14.5)"),
            (min(sp_d) < -0.005 or min(mx_d) < -0.005, f"worst_seed_drop (min_sp={min(sp_d):+.4f}, min_mx={min(mx_d):+.4f})"),
            ("internet_enabled_in_metadata" in cand.get("static_risks", []), "internet_enabled_in_metadata"),
        ) if cond
    ]
    return {
        "verdict": "WARN" if warns else "PASS",
        "advisory_only": True,
        "reasons": warns or ["all_regimes_stable_against_0729_anchor"],
        "deltas_vs_anchor": {"full_k18": d_full, "sparse_k1_4": d_sp, "singleton_k1": d_k1, "mixed_753053": d_mx},
        "regime_stats": {"full_k18": cand["full_k18"], "sparse_k1_4": _stats(sp_c), "singleton_k1": _stats(k1_c), "mixed_753053": _stats(mx_c)},
        "full_minus_sparse_gap": infl_c,
        "anchor_full_minus_sparse_gap": infl_a,
        "excess_bijection_inflation": ex_infl,
        "worst_slice_ba": round(min(cand["full_k18"], min(sp_c), min(k1_c), min(mx_c)), 6),
        "seed_direction_consistency": round(max(pos, neg, len(sp_d) - pos - neg) / len(sp_d), 4),
    }


def _read_ledger_unlocked(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.is_file():
        return json.loads(ledger_path.read_text(encoding="utf-8"))
    return {"schema_version": "1.0", "anchor_ref": ANCHOR_REF, "entries": []}


def _check_confirm_quota_unlocked(ledger_path: Path, batch_id: str, bundle_sha256: str, max_per_batch: int) -> None:
    ledger = _read_ledger_unlocked(ledger_path)
    entries: list[dict[str, Any]] = ledger.get("entries", [])
    b_shas = {e["bundle_sha256"] for e in entries if e.get("batch_id") == batch_id}
    if bundle_sha256 not in b_shas and len(b_shas) >= max_per_batch:
        raise RuntimeError(f"Holdout confirm quota exceeded for batch '{batch_id}': {len(b_shas)}/{max_per_batch}")


def _record_confirm_ledger_unlocked(
    ledger_path: Path, batch_id: str, candidate_id: str, bundle_sha256: str, entry_sha256: str,
    split_tag: str, summary: dict[str, Any], *, max_per_batch: int = 2, warn_total: int = 10,
) -> dict[str, Any]:
    ledger = _read_ledger_unlocked(ledger_path)
    entries: list[dict[str, Any]] = ledger.setdefault("entries", [])
    b_shas = {e["bundle_sha256"] for e in entries if e.get("batch_id") == batch_id}
    if bundle_sha256 not in b_shas and len(b_shas) >= max_per_batch:
        raise RuntimeError(f"Holdout confirm quota exceeded for batch '{batch_id}': {len(b_shas)}/{max_per_batch}")
    entries.append({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "batch_id": batch_id,
        "candidate_id": candidate_id,
        "bundle_sha256": bundle_sha256,
        "entry_sha256": entry_sha256,
        "split": split_tag,
        "verdict": summary["verdict"],
        "deltas_vs_anchor": summary["deltas_vs_anchor"],
        "regime_stats": summary["regime_stats"],
        "full_minus_sparse_gap": summary["full_minus_sparse_gap"],
    })
    ledger["total_confirmations"] = len(entries)
    _atomic_write_json(ledger_path, ledger)
    return {
        "total_confirmations": len(entries),
        "batch_distinct_count": len(b_shas | {bundle_sha256}),
        "max_per_batch": max_per_batch,
        "overuse_warning": len(entries) >= warn_total,
    }


def record_confirm_ledger(
    ledger_path: Path, batch_id: str, candidate_id: str, bundle_sha256: str, entry_sha256: str,
    split_tag: str, summary: dict[str, Any], *, max_per_batch: int = 2, warn_total: int = 10,
) -> dict[str, Any]:
    with _ledger_lock(Path(ledger_path)):
        return _record_confirm_ledger_unlocked(
            Path(ledger_path), batch_id, candidate_id, bundle_sha256, entry_sha256,
            split_tag, summary, max_per_batch=max_per_batch, warn_total=warn_total,
        )


def _isolation_provenance(mode: str) -> dict[str, Any]:
    return {
        "fold_assignment_method": "frozen_upstream_150_prompt_table_zero_label_y",
        "confirm_fold_4_isolation": (
            "Kaushik upstream 5-fold L24 adapter k=4 is 100% blind to Fold 4; "
            "confirm mode evaluates strictly within Fold 4 (30 prompts / 540 rows, including Fold-4-only Mixed batches) "
            "with zero Folds 0..3 evaluation rows and strictly fold-local PB-115, 54d legacy head, Residual, entropy_ref, prior, and lexical IDF."
        ),
        "dev_folds_0_3_boundary": (
            "dev mode (Folds 0..3) fits PB-115, 54d legacy head, Residual, entropy_ref, prior, and lexical IDF strictly within Folds 0..3 "
            "(zero Fold 4 rows); note upstream Kaushik 5-fold L24 adapters k=0..3 saw Fold 4 during upstream training, so dev is for development comparison only."
        ),
        "active_mode": mode,
    }


def format_plain_report(rep: dict[str, Any]) -> str:
    j, st, dl = rep["judgment"], rep["judgment"]["regime_stats"], rep["judgment"]["deltas_vs_anchor"]
    lines = [
        f"【Name That LLM 稳定性确认（纯辅助，不自动提交）】结论: {j['verdict']}",
        f"- 候选: {rep['candidate_id']} | entry_sha256={rep['candidate_entry_sha256'][:12]} | 基准锚点: 0.729 ({ANCHOR_REF})",
        f"- 模式: {rep['mode']} (folds={rep['eval_folds']}) | 种子数: {len(rep['seeds_used'])} (扩跑={rep['expanded_seeds']})",
        f"- 隔离口径: 无标签冻结原厂150题切折；confirm(Fold 4)仅用盲测adapter k=4与Fold 4内Mixed批；dev(Folds 0..3)仅作开发对照",
        f"- Full(k=18): {st['full_k18']:.4f} (Δ={dl['full_k18']:+.4f}) | Sparse(k=1..4): {st['sparse_k1_4']['mean']:.4f}±{st['sparse_k1_4']['std']:.4f} (Δ={dl['sparse_k1_4']:+.4f})",
        f"- Singleton(k=1): {st['singleton_k1']['mean']:.4f}±{st['singleton_k1']['std']:.4f} (Δ={dl['singleton_k1']:+.4f}) | Mixed(#753053): {st['mixed_753053']['mean']:.4f}±{st['mixed_753053']['std']:.4f} (Δ={dl['mixed_753053']:+.4f})",
        f"- 满题虚高差(Full-Sparse): {j['full_minus_sparse_gap']:+.4f} (超额={j['excess_bijection_inflation']:+.4f}) | 种子方向一致率: {j['seed_direction_consistency']:.0%}",
        f"- 判定原因: {'; '.join(j['reasons'])}",
    ]
    if rep.get("ledger"):
        lg = rep["ledger"]
        lines.append(
            f"- 确认集台账: 累计 {lg['total_confirmations']} 次 | 本批 {lg['batch_distinct_count']}/{lg['max_per_batch']}"
            + (" [警戒：确认集已使用>=10次，谨防过拟合！]" if lg["overuse_warning"] else "")
        )
    return "\n".join(lines)


def run_confirmation(
    candidate_path: Path, *, mode: str = "dev", batch_id: str = "default", candidate_id: str = "",
    anchor_path: Path = DEFAULT_ANCHOR_PATH, data_root: Path = DEFAULT_DATA_ROOT, ledger_path: Path | None = None,
    init_seeds: int = 3, expand_seeds: int = 7, max_per_batch: int = 2, verify_anchor_sha: bool = True,
) -> dict[str, Any]:
    if mode not in ("dev", "confirm"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'dev' or 'confirm'")
    data_root_p = Path(data_root)
    resolved_ledger = Path(ledger_path) if ledger_path is not None else (data_root_p / DEFAULT_LEDGER_PATH.name)
    cand_b, anc_b = resolve_candidate_bundle(candidate_path), resolve_candidate_bundle(anchor_path)
    if verify_anchor_sha and anc_b["entry_sha256"] != ANCHOR_SHA256:
        raise ValueError(f"Anchor 0.729 SHA-256 mismatch: expected {ANCHOR_SHA256}, got {anc_b['entry_sha256']}")

    eval_folds: tuple[int, ...] = (CONFIRM_FOLD,) if mode == "confirm" else DEV_FOLDS
    seeds_init = SEED_POOL[: max(1, min(init_seeds, len(SEED_POOL)))]
    same = cand_b["bundle_sha256"] == anc_b["bundle_sha256"]
    cid = candidate_id or cand_b["entry"].stem

    def _execute() -> tuple[dict[str, Any], dict[str, Any], tuple[int, ...], bool, list[str], dict[str, Any]]:
        ds = load_verified_dataset(data_root_p)
        with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_c:
            eval_a = _fit_bundle_evaluator(anc_b, ds, eval_folds, Path(td_a))
            eval_c = eval_a if same else _fit_bundle_evaluator(cand_b, ds, eval_folds, Path(td_c))
            anc_res = eval_a(seeds_init)
            cand_res = anc_res if same else eval_c(seeds_init)
            expand, exp_reasons = should_expand_seeds(cand_res, anc_res)
            seeds_used = SEED_POOL[: min(expand_seeds, len(SEED_POOL))] if (expand and expand_seeds > len(seeds_init)) else seeds_init
            if len(seeds_used) > len(seeds_init):
                anc_res = eval_a(seeds_used, anc_res)
                cand_res = anc_res if same else eval_c(seeds_used, cand_res)
        judgment = judge_advisory(cand_res, anc_res)
        return anc_res, cand_res, seeds_used, expand, exp_reasons, judgment

    if mode == "confirm":
        with _ledger_lock(resolved_ledger):
            _check_confirm_quota_unlocked(resolved_ledger, batch_id, cand_b["bundle_sha256"], max_per_batch)
            anc_res, cand_res, seeds_used, expand, exp_reasons, judgment = _execute()
            ledger_info = _record_confirm_ledger_unlocked(
                resolved_ledger, batch_id, cid, cand_b["bundle_sha256"], cand_b["entry_sha256"],
                f"fold_{CONFIRM_FOLD}", judgment, max_per_batch=max_per_batch,
            )
    else:
        anc_res, cand_res, seeds_used, expand, exp_reasons, judgment = _execute()
        ledger_info = None

    sparse_mean = float(judgment["regime_stats"]["sparse_k1_4"]["mean"])
    if not math.isfinite(sparse_mean):
        raise ValueError(f"Non-finite sparse_k1_4 mean: {sparse_mean!r}")

    rep = {
        "schema_version": "1.1",
        "valid": True,
        "ok": True,
        "metric": "official_balanced_accuracy",
        "official_balanced_accuracy": sparse_mean,
        "advisory_only": True,
        "mode": mode,
        "eval_folds": list(eval_folds),
        "isolation_provenance": _isolation_provenance(mode),
        "candidate_id": cid,
        "candidate_path": str(cand_b["entry"]),
        "candidate_entry_sha256": cand_b["entry_sha256"],
        "candidate_bundle_sha256": cand_b["bundle_sha256"],
        "anchor_ref": ANCHOR_REF,
        "anchor_public_lb": ANCHOR_PUBLIC_LB,
        "anchor_entry_sha256": anc_b["entry_sha256"],
        "seeds_used": list(seeds_used),
        "expanded_seeds": expand,
        "expansion_reasons": exp_reasons,
        "candidate_metrics": cand_res,
        "anchor_metrics": anc_res,
        "judgment": judgment,
        "ledger": ledger_info,
    }
    rep["plain_summary"] = format_plain_report(rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Advisory-only Name That LLM stability & holdout confirmation tool.",
        epilog=CPU_ML_ENV_HINT,
    )
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--mode", choices=("dev", "confirm"), default="dev")
    ap.add_argument("--batch-id", default="default")
    ap.add_argument("--candidate-id", default="")
    ap.add_argument("--anchor", type=Path, default=DEFAULT_ANCHOR_PATH)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--ledger", type=Path, default=None, help="Confirm ledger JSON path (default: <data-root>/confirm_ledger.json)")
    ap.add_argument("--init-seeds", type=int, default=3)
    ap.add_argument("--expand-seeds", type=int, default=7)
    ap.add_argument("--max-per-batch", type=int, default=2)
    ap.add_argument("--output-json", type=Path, default=None)
    a = ap.parse_args(argv)
    resolved_ledger = a.ledger if a.ledger is not None else (a.data_root / DEFAULT_LEDGER_PATH.name)
    try:
        rep = run_confirmation(
            a.candidate,
            mode=a.mode,
            batch_id=a.batch_id,
            candidate_id=a.candidate_id,
            anchor_path=a.anchor,
            data_root=a.data_root,
            ledger_path=resolved_ledger,
            init_seeds=a.init_seeds,
            expand_seeds=a.expand_seeds,
            max_per_batch=a.max_per_batch,
        )
    except Exception as exc:
        if a.output_json and not (a.output_json.exists() and a.output_json.stat().st_size > 0):
            _atomic_write_json(
                a.output_json,
                {
                    "schema_version": "1.1",
                    "valid": False,
                    "ok": False,
                    "metric": "official_balanced_accuracy",
                    "official_balanced_accuracy": None,
                    "error": f"{type(exc).__name__}: {exc}"[-2000:],
                },
            )
        raise
    if a.output_json:
        _atomic_write_json(a.output_json, rep)
    print(rep["plain_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
