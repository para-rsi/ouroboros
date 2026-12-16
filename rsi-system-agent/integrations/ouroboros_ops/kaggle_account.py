"""Host-side Kaggle SDK subprocess driver, staging, and reconciliation helpers."""
from importlib.util import find_spec
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
from ouroboros_harness.contracts import artifact_hash
from ouroboros_harness.sandbox import Sandbox, SandboxConfig
from integrations.ouroboros_ops._host import identifier, read_object
from integrations.ouroboros_ops.control_plane import private_file
from integrations.ouroboros_ops.kaggle_bridge import PlatformRejected, PlatformUnavailable
BUILTIN_KAGGLE_DELIVERY_SRC = Path(__file__).resolve().parents[1] / "kaggle_delivery"
_LEGACY_ROOTS = (Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host"), Path("/mnt/disk1/zengzhitao/rsi-research-host"), Path("/mnt/disk0/zzt/rsi-research-host"))
_SLUG_RE, _ASSET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"), re.compile(r"(?:file://)?/assets/")
_DIAG_RE = re.compile(r"^(type_c_(?:bundle_rejected|gpu_required|missing_baseline_sources|local_asset_path)|type_c_staged_smoke_failed: (?:rc=-?\d+|timeout|schema_invalid)|type_c_forbidden_pattern: rule#\d+|type_c_source_too_large: \d+ > \d+|type_c_unapproved_source: (?:dataset|kernel|model)_sources=\[[^\n\r]{1,220}\])$")
class _CreateDatasetPrecheckError(RuntimeError):
    def __init__(self, exc):
        super().__init__(str(exc))
        self.original = exc
def resolve_kaggle_delivery_src(explicit=None):
    b = BUILTIN_KAGGLE_DELIVERY_SRC.resolve()
    if not explicit or not str(explicit).strip():
        if (b / "rsi_ml/type_c_validator.py").is_file():
            return b
        raise FileNotFoundError(f"built-in kaggle_delivery missing: {b}")
    p = Path(explicit).expanduser().resolve()
    return b if (p in (b, b.parent, *_LEGACY_ROOTS, *(r / "src" for r in _LEGACY_ROOTS)) and (b / "rsi_ml/type_c_validator.py").is_file()) else next((c for c in (p, p / "src") if (c / "rsi_ml/type_c_validator.py").is_file()), p)
def _rio(src=None):
    sp = str(src or BUILTIN_KAGGLE_DELIVERY_SRC)
    if (src or find_spec("rsi_ml") is None) and sp not in sys.path:
        sys.path.insert(0, sp)
    from rsi_ml import io as rio
    return rio
_field = lambda o, *ns, default=None: next((v for n in ns if (v := o.get(n) if isinstance(o, dict) else getattr(o, n, None)) is not None), default)
_is_tr = lambda exc: isinstance(exc, (PlatformUnavailable, _CreateDatasetPrecheckError, ConnectionError, TimeoutError)) or _rio()._is_transient_net_error(exc)
_unavail = lambda pfx, exc: f"{pfx}:{f'status_{st}' if (st := _rio()._exc_http_status(exc)) is not None else type(exc).__name__}"[:180]
_api_user = lambda api: str(fn(getattr(api, "CONFIG_NAME_USER", "username")) or "").strip() if callable(fn := getattr(api, "get_config_value", None)) else ""
def _submissions(api, competition, *, expected_owner=None):
    if expected_owner and (cur := _api_user(api).lower()) and cur != str(expected_owner).strip().lower():
        raise PlatformRejected("kaggle_account_identity_mismatch")
    raw = api.competition_submissions(competition, page_size=50)
    if (raw := getattr(raw, "submissions", None) if not isinstance(raw, (list, tuple)) else raw) is None:
        raise PlatformUnavailable("kaggle_submissions_incomplete")
    eo = str(expected_owner or "").strip().lower()
    return [s for s in raw if not ((eo and (so := str(_field(s, "owner", "submittedBy", "submitted_by", default="") or "").strip().lower()) and so != eo) or ((sc := str(_field(s, "competition", default="") or "").strip().lower()) and sc != competition.lower()))]
def reconcile_submission_detail(api, competition, message, *, field=_field, expected_owner=None):
    for s in _submissions(api, competition, expected_owner=expected_owner):
        if str(field(s, "description", "message", default="") or "") == message:
            if not (ref := str(field(s, "ref", "id", default="") or "").strip()):
                return {"found": False, "ref": None}
            st, pub = _rio()._norm_state(field(s, "status")), field(s, "public_score", "publicScore")
            return {"found": True, "ref": ref, "status": st, **({"public_score": float(pub)} if pub not in (None, "") and st == "complete" else {})}
    return {"found": False, "ref": None}
def poll_submission_score(api, competition, ref, *, field=_field, expected_owner=None):
    for s in _submissions(api, competition, expected_owner=expected_owner):
        if str(field(s, "ref", "id", default="") or "") == str(ref):
            st, pub = _rio()._norm_state(field(s, "status")), field(s, "public_score", "publicScore")
            return {"ref": str(ref), "status": "scored", "public_score": float(pub)} if (st == "complete" and pub not in (None, "")) else {"ref": str(ref), "status": "failed" if st == "error" else "pending"}
    return {"ref": str(ref), "status": "pending"}
def submit_submission_once(api, *, competition, message, is_type_c, artifact_path="", kernel_ref=None, kernel_version=None, filename="submission.csv", verify_private=None, field=_field, expected_owner=None):
    if expected_owner and (cur := _api_user(api).lower()) and cur != str(expected_owner).strip().lower():
        raise PlatformRejected("kaggle_account_identity_mismatch")
    try:
        res = (verify_private(api, kernel_ref, int(kernel_version)) if verify_private else None) or api.competition_submit_code(filename, message, competition, kernel_ref, int(kernel_version), quiet=True) if is_type_c else api.competition_submit(str(artifact_path), message, competition, quiet=True)
    except Exception as exc:
        msg = _rio().format_api_error(exc, max_len=200)
        if getattr(exc, "pre_create_failed", False) or "pre_create" in msg.lower() or "start_blob_upload" in msg.lower():
            return {"rejection": msg, "pre_create_failed": True}
        return {"unavailable": _unavail("kaggle_submit_unavailable", exc)} if _is_tr(exc) else {"rejection": msg}
    if (ref := str(field(res, "ref", "id", default="") or "").strip()):
        return {"ref": ref}
    up_fail = getattr(api, "COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE", None)
    return {"rejection": str(up_fail), "pre_create_failed": True} if (up_fail and str(field(res, "message", default="") or "") == str(up_fail)) else {"unavailable": "kaggle_submit_missing_ref"}
def _probe_owner_list(api, fn_name, slug, owner, field):
    if not callable(fn := getattr(api, fn_name, None)):
        return None
    want = f"{owner}/{slug}".lower()
    for page in (1, 2):
        try:
            rows = fn(mine=True, search=slug, page=page) or []
        except TypeError:
            rows = fn(mine=True, search=slug) if page == 1 else []
        if (hit := next((r for r in rows if str(field(r, "ref", "slug", default="") or "").strip().lower() in (want, slug.lower())), None)) is not None or len(rows) < 20:
            return hit
    return None
def reconcile_kernel_push_status(api, kernel_ref, *, field=_field, fetch_meta=None):
    owner, _, slug = str(kernel_ref or "").partition("/")
    meta = None
    try:
        meta = fetch_meta(api, kernel_ref) if callable(fetch_meta) else None
    except Exception as exc:
        if _rio()._exc_http_status(exc) != 404:
            return {"status": "unknown", "version": 0, "reason": _unavail("kaggle_kernel_probe", exc)}
    if meta is None:
        try:
            meta = _probe_owner_list(api, "kernels_list", slug, owner, field)
        except Exception as exc:
            return {"status": "unknown", "version": 0, "reason": _unavail("kaggle_kernel_probe", exc)}
    ver = _rio()._pos_int(meta, "currentVersionNumber", "current_version_number", "versionNumber", "version_number") if meta else 0
    return {"status": "present" if ver > 0 else "absent", "version": ver, "exists": ver > 0}
def _scan_dir_rules(root, patterns):
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not p.is_symlink() and p.stat().st_size <= 2097152 and b"\x00" not in (raw := p.read_bytes()):
            txt = raw.decode("utf-8", errors="replace")
            if _ASSET_RE.search(txt):
                return "type_c_local_asset_path"
            if (hit := next((f"type_c_forbidden_pattern: rule#{i}" for i, pat in enumerate(patterns, 1) if re.search(pat, txt)), None)):
                return hit
    return None
def _check_approved_sources(meta, settings, *, companion_ref=None):
    if "approved_sources" not in settings:
        return None
    allow = settings.get("approved_sources") or {}
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        allowed = {str(x).strip() for x in (allow.get(k) or []) if str(x).strip()} | ({companion_ref} if k == "dataset_sources" and companion_ref else set())
        if (bad := sorted(sv if _SLUG_RE.match(sv) else "[invalid-slug]" for s in (meta.get(k) or []) if (sv := str(s or "").strip()) and sv not in allowed)):
            return f"type_c_unapproved_source: {k}=[{', '.join(bad)}]"
    return None
def _stage(row, binding=None, *, outbox=None, owner=None, asset_delivery=None, kaggle_delivery_src=None):
    sp = str(resolve_kaggle_delivery_src(kaggle_delivery_src))
    if sp not in sys.path:
        sys.path.insert(0, sp)
    from rsi_ml.mid_delivery import _check_kernel_source_size, _stage_dataset_and_kernel
    from rsi_ml.type_c_validator import validate_type_c_bundle
    art, settings = Path(row.get("artifact_path") or row.get("bundle_dir") or row.get("candidate_dir")), dict(row.get("settings") or {})
    if asset_delivery is not None and hasattr(asset_delivery, "for_staging") and (vo := (asset_delivery.for_staging() or {}).get("verified_originals")):
        settings["verified_originals"] = dict(vo)
    rej = lambda det: ({"rejection": "type_c_bundle_rejected", "public_detail": det} if binding is None else (_ for _ in ()).throw(PlatformRejected("type_c_bundle_rejected", public_detail=det)))
    if (val := validate_type_c_bundle(art)).get("ok") is False or val.get("valid") is False:
        return rej("type_c_bundle_rejected")
    meta = json.loads((art / "kernel-metadata.json").read_text("utf-8"))
    bm = json.loads((Path(row["baseline"]) / "kernel-metadata.json").read_text("utf-8")) if row.get("baseline") and (Path(row["baseline"]) / "kernel-metadata.json").is_file() else {}
    pats, item_id = list(settings.get("forbid_patterns") or []), identifier(row.get("id") or "stage")
    pre = ("type_c_gpu_required" if (settings.get("require_gpu") or bm.get("enable_gpu")) and not meta.get("enable_gpu") else ("type_c_missing_baseline_sources" if settings.get("require_baseline_sources") and bm and any(not set(bm.get(k) or []).issubset(set(meta.get(k) or [])) for k in ("dataset_sources", "kernel_sources", "model_sources")) else None)) or _check_approved_sources(meta, settings) or _scan_dir_rules(art, pats)
    if pre:
        return rej(pre)
    sroot = (Path(outbox) if outbox else Path(row.get("outbox") or row.get("staging_root") or art.parent)) / item_id
    try:
        up, kdir, dref, kref = _stage_dataset_and_kernel({"key": item_id, "bundle_dir": str(art), "bundle_fingerprint": row.get("artifact_sha") or artifact_hash(art)}, {"competition": row["competition"], **settings}, sroot, owner or row.get("owner") or row["account"])
        sm = json.loads((Path(kdir) / "kernel-metadata.json").read_text("utf-8"))
        if (b2 := _check_approved_sources(sm, settings, companion_ref=dref)) or any(d and (b2 := _scan_dir_rules(d, pats)) for d in (kdir, up)):
            shutil.rmtree(sroot, ignore_errors=True)
            return rej(b2)
        if settings.get("max_kernel_source_bytes"):
            try:
                _check_kernel_source_size(kdir, settings)
            except Exception as exc:
                shutil.rmtree(sroot, ignore_errors=True)
                return rej(f"type_c_source_too_large: {m.group(1)} > {m.group(2)}" if (m := re.search(r"(\d+)\D*>\D*(\d+)", str(exc))) else "type_c_bundle_rejected")
    except Exception:
        shutil.rmtree(sroot, ignore_errors=True)
        return rej("type_c_bundle_rejected")
    return {"dataset_dir": str(up) if up else None, "kernel_dir": str(kdir), "dataset_ref": dref, "kernel_ref": kref, "sources": {k: list(sm.get(k) or []) for k in ("dataset_sources", "kernel_sources", "model_sources")}, "smoke_checks": {"static_validator": True}}
def _sdk_run(op, row, api, rio, eo, comp):
    if op == "quota":
        from rsi_ml.mid_quota import resolve_mid_quota
        r = resolve_mid_quota(comp, api=api, settings=dict(enabled=True, reserve_final=row["reserve_final"], is_kernels_only=row["type"] == "type_c", claim_messages=row.get("claim_messages")))
        return {k: r[k] for k in ("competition", "source", "status", "remaining_today", "used_today", "daily_limit", "max_mid", "is_kernels_only", "submissions_disabled", "counted_messages", "claim_days") if k in r}
    if op in ("create_dataset", "dataset_status"):
        ow, _, sl = row["dataset_ref"].partition("/")
        try:
            if op == "create_dataset":
                if (err := _field(api.dataset_create_new(row["dataset_dir"], public=False, quiet=True, dir_mode="zip"), "error")):
                    raise RuntimeError(str(err))
                return {"dataset_ref": row["dataset_ref"], "created": True}
            txt = str(rio._retry_net(lambda: api.dataset_status(row["dataset_ref"])) or "").strip().lower()
            return {"status": "ready"} if "ready" in txt else ({"status": "failed", "detail": txt} if any(k in txt for k in ("error", "fail")) else {"status": "pending"})
        except Exception as exc:
            st = rio._exc_http_status(exc)
            if op == "create_dataset" and (st == 403 or "already" in str(exc).lower()) and _probe_owner_list(api, "dataset_list", sl, ow, _field) is not None:
                return {"dataset_ref": row["dataset_ref"], "already_exists": True}
            if op == "dataset_status" and st in (403, 404):
                return {"status": "pending" if _probe_owner_list(api, "dataset_list", sl, ow, _field) is not None else "absent"}
            raise
    from rsi_ml.mid_publisher import _fetch_owner_kernel_metadata, _verify_owner_kernel_private
    if op == "push_kernel":
        res = api.kernels_push(row["kernel_dir"])
        return {"unavailable": f"kaggle_push_kernel_error:{str(err)[:160]}"} if (err := _field(res, "error")) else {"version": rio._pos_int(res, "versionNumber", "version_number", "currentVersionNumber"), **({"kernel_id": kid} if (kid := rio._pos_int(res, "id", "kernel_id", "kernelId")) else {})}
    if op == "kernel_probe":
        return reconcile_kernel_push_status(api, row["kernel_ref"], field=_field, fetch_meta=_fetch_owner_kernel_metadata)
    if op == "kernel_status":
        kref, fn_out, ver = row["kernel_ref"], row.get("filename", "submission.csv"), int(row.get("kernel_version") or 0)
        if ver <= 0:
            if (pr := reconcile_kernel_push_status(api, kref, field=_field, fetch_meta=_fetch_owner_kernel_metadata))["status"] in ("absent", "unknown"):
                return {"status": "absent" if pr["status"] == "absent" else "pending", "version": 0, "reason": pr.get("reason", "kernel_not_found")}
            ver = int(pr.get("version") or 0)
        st = rio._retry_net(lambda: api.kernels_status(kref))
        if (sn := rio._norm_state(raw_st := _field(st, "status", default=""))) != "complete":
            return {"status": "failed" if sn == "error" else "pending", "version": ver, **({"detail": str(_field(st, "failure_message", "failureMessage", default=raw_st) or raw_st)[:200]} if sn == "error" else {})}
        _verify_owner_kernel_private(api, kref, ver)
        out_fn = fn_out
        if callable(getattr(api, "kernels_output", None)):
            with tempfile.TemporaryDirectory(prefix="kg-out-", dir="/tmp") as td:
                api.kernels_output(kref, path=td, quiet=True)
                out_fn = fn_out if any(Path(td).rglob(fn_out)) else None
        return {"status": "ready" if out_fn else "pending", "version": ver, **({"filename": out_fn} if out_fn else {})}
    if op == "reconcile":
        return reconcile_submission_detail(api, comp, row["message"], field=_field, expected_owner=eo)
    if op == "submit":
        return submit_submission_once(api, competition=comp, message=row["message"], is_type_c=row["type"] == "type_c", artifact_path=row.get("artifact_path", ""), kernel_ref=row.get("kernel_ref"), kernel_version=row.get("kernel_version"), filename=row.get("filename", "submission.csv"), verify_private=_verify_owner_kernel_private, field=_field, expected_owner=eo)
    if op == "score":
        return {k: v for k, v in poll_submission_score(api, comp, row["ref"], field=_field, expected_owner=eo).items() if k in ("ref", "status", "public_score")}
    return {"status": "ready", "visible": True} if op in ("visibility", "source_visibility") else {"rejection": f"unsupported_kaggle_op:{op}"}
def _sdk(op, row, *, api=None):
    rio = _rio()
    if api is None:
        from kaggle import api
    if not (user := _api_user(api)) and callable(getattr(api, "authenticate", None)):
        rio._retry_net(api.authenticate)
        user = _api_user(api)
    eo, lm, comp = str(row.get("expected_owner") or row["account"]).strip().lower(), str(row.get("locked_main_account") or "zhitaoz").strip().lower(), row["competition"]
    if user.lower() != eo:
        return {"rejection": "kaggle_account_identity_mismatch"}
    if user.lower() == lm and row.get("allow_main_account_explicit_ack") is not True:
        return {"rejection": "main_account_requires_explicit_ack"}
    try:
        return _sdk_run(op, row, api, rio, eo, comp)
    except Exception as exc:
        return {"unavailable": _unavail(f"kaggle_{op}_unavailable", exc)} if _is_tr(exc) else {"rejection": rio.format_api_error(exc, max_len=200)}
def _check_resp(resp):
    if resp.get("rejection") and not resp.get("pre_create_failed"):
        det = resp.get("public_detail")
        raise PlatformRejected(str(resp["rejection"]), public_detail=(det if isinstance(det, str) and _DIAG_RE.match(det) else None))
    if resp.get("unavailable"):
        raise PlatformUnavailable(str(resp["unavailable"]))
    return resp
class KaggleProcess:
    def __init__(self, python, kaggle_delivery_src, accounts_file=None, *, outbox=None, allowed_accounts=None, locked_main_account="zhitaoz", allow_main_account_explicit_ack=False, api_factory=None, owner_map=None, asset_delivery=None, runner=None, **kwargs):
        self.python, self.kaggle_delivery_src = Path(python), resolve_kaggle_delivery_src(kaggle_delivery_src)
        self.accounts_file, self.outbox = (Path(accounts_file) if accounts_file else None), (Path(outbox) if outbox else None)
        self.allowed_accounts = {str(a).strip().lower() for a in (allowed_accounts or ())} if allowed_accounts is not None else None
        if not isinstance(allow_main_account_explicit_ack, bool):
            raise ValueError("allow_main_account_explicit_ack must be a boolean")
        self.locked_main_account, self.allow_main_account_explicit_ack = str(locked_main_account or "zhitaoz").strip().lower(), allow_main_account_explicit_ack is True
        self.api_factory, self.asset_delivery, self.runner, self.owner_map = api_factory, asset_delivery, runner or subprocess.run, {str(k).strip().lower(): str(v).strip().lower() for k, v in (owner_map or {}).items()}
        [setattr(self, k, float(kwargs.get(k, d))) for k, d in (("csv_submit_timeout", 120.0), ("direct_zip_submit_timeout", 300.0), ("create_dataset_timeout", 900.0), ("push_kernel_timeout", 180.0))]
    def _profiles(self):
        if not (self.accounts_file and self.accounts_file.is_file()):
            return {}
        raw = read_object(private_file(self.accounts_file), "Kaggle account profiles").get("accounts") or {}
        return {str(k).strip().lower(): (v if isinstance(v, dict) else {}) for k, v in raw.items()}
    def resolved_owner(self, account):
        k = str(account or "").strip().lower()
        p = self._profiles().get(k) or {}
        return self.owner_map[k] if k in self.owner_map else next((p[f].strip().lower() for f in ("owner", "username", "kaggle_username", "account") if isinstance(p.get(f), str) and p[f].strip()), k)
    def _invoke(self, op, row, *, authenticated=True, timeout=120.0):
        env = {**os.environ, "PYTHONPATH": f"{self.kaggle_delivery_src}:{Path(__file__).resolve().parents[1]}:{Path(__file__).resolve().parents[2]}"}
        if authenticated and (acct := str(row.get("account") or "").strip().lower()):
            env["KAGGLE_USERNAME"] = self.resolved_owner(acct)
            if (tf := (self._profiles().get(acct) or {}).get("token_file")):
                env["KAGGLE_API_TOKEN"] = private_file(tf).read_text("utf-8").strip()
        cp = self.runner([str(self.python), "-B", "-m", "integrations.ouroboros_ops.kaggle_account", "--sdk", op, str(self.kaggle_delivery_src)], input=json.dumps(row), text=True, capture_output=True, env=env, timeout=timeout)
        if cp.returncode != 0 or not (cp.stdout or "").strip():
            raise PlatformUnavailable(f"kaggle_sdk_failed:{cp.returncode}")
        return _check_resp(json.loads(cp.stdout.splitlines()[-1]))
    def preflight(self, account=None):
        if not (self.kaggle_delivery_src / "rsi_ml/type_c_validator.py").is_file():
            raise PlatformRejected("kaggle_sdk_or_research_host_unavailable")
        return self._invoke("sdk_preflight", {"account": account} if account else {}, authenticated=bool(account), timeout=60.0)
    def call(self, op, row, *, timeout=120.0):
        acct = str(row.get("account") or "").strip().lower()
        if self.allowed_accounts is not None and acct not in self.allowed_accounts:
            raise PlatformRejected(f"kaggle_account_not_allowed:{acct}")
        req = {**row, "account": acct, "expected_owner": self.resolved_owner(acct), "locked_main_account": self.locked_main_account, "allow_main_account_explicit_ack": self.allow_main_account_explicit_ack}
        return _check_resp(_sdk(op, req, api=self.api_factory(acct))) if callable(self.api_factory) else self._invoke(op, req, authenticated=True, timeout=timeout)
    def stage(self, row, binding):
        ow = self.resolved_owner(row.get("account") or "")
        tc = dict(getattr(getattr(binding, "task", None), "type_c", None) or {})
        settings = dict(row.get("settings") or {})
        for k in ("approved_sources", "forbid_patterns", "require_gpu", "max_kernel_source_bytes", "companion_dataset_prefix", "kernel_slug_prefix", "runtime", "smoke_entrypoint", "smoke_timeout_seconds"):
            if k in tc:
                settings[k] = tc[k]
        if "require_baseline_sources" in row:
            settings["require_baseline_sources"] = bool(row["require_baseline_sources"])
        elif "require_baseline_sources" in tc:
            settings["require_baseline_sources"] = bool(tc["require_baseline_sources"])
        if self.asset_delivery is not None and hasattr(self.asset_delivery, "for_staging") and (vo := (self.asset_delivery.for_staging() or {}).get("verified_originals")):
            settings["verified_originals"] = dict(vo)
        baseline = str(Path(binding.t0).resolve()) if getattr(binding, "t0", None) is not None else row.get("baseline")
        req = {**row, "owner": ow, "outbox": str(self.outbox) if self.outbox else None, "settings": settings, **({"baseline": baseline} if baseline else {})}
        staged = _check_resp(_stage(req, asset_delivery=self.asset_delivery, kaggle_delivery_src=self.kaggle_delivery_src, outbox=self.outbox, owner=ow)) if callable(self.api_factory) else self._invoke("stage", req, authenticated=False)
        if tc.get("smoke_entrypoint") and staged.get("kernel_dir"):
            with tempfile.TemporaryDirectory(prefix="tc-smoke-", dir="/tmp") as td:
                work, state, out_f = Path(td) / "work", Path(td) / "state", Path(td) / str(row.get("filename") or "submission.csv")
                work.mkdir(), state.mkdir()
                try:
                    cp = Sandbox(SandboxConfig(work, state, {"/kernel": Path(staged["kernel_dir"])})).run([str(self.python), str(binding.root / tc["smoke_entrypoint"]), str(staged["kernel_dir"]), str(out_f)], timeout=float(tc.get("smoke_timeout_seconds") or 120.0))
                except subprocess.TimeoutExpired:
                    raise PlatformRejected("type_c_staged_smoke_failed", public_detail="type_c_staged_smoke_failed: timeout") from None
                if cp.returncode != 0:
                    raise PlatformRejected("type_c_staged_smoke_failed", public_detail=f"type_c_staged_smoke_failed: rc={cp.returncode}")
                try:
                    binding.schema.check(out_f, development=False, submission=True)
                except Exception:
                    raise PlatformRejected("type_c_staged_smoke_failed", public_detail="type_c_staged_smoke_failed: schema_invalid") from None
        return staged
def sdk_main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    op, src = (args[1], args[2]) if (len(args) >= 3 and args[0] == "--sdk") else ((args[0] if args else "ready"), None)
    if op in ("ready", "sdk_preflight"):
        ok = (not src or (Path(src) / "rsi_ml/type_c_validator.py").is_file()) and all(find_spec(n) for n in ("kaggle", "kagglesdk", "rsi_ml"))
        print(json.dumps({"status": "ready"} if ok else {"rejection": "kaggle_sdk_or_research_host_unavailable"}))
        return 0
    src and _rio(src)
    payload = json.loads(sys.stdin.read() or "{}")
    print(json.dumps(_stage(payload, kaggle_delivery_src=src) if op == "stage" else _sdk(op, payload)))
    return 0
if __name__ == "__main__":
    sys.exit(sdk_main())
