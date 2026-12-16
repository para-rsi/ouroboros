"""GPU16 admission and verification for fixed public model and dataset releases."""
from contextlib import suppress
from http.client import HTTPException
import json, re, shutil, subprocess, sys, time
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import quote, urlsplit
from uuid import uuid4
from integrations.ouroboros_core._host import locked, read_object, write_object
from integrations.ouroboros_core.assets import ASSET_LIMITS, ASSET_REQUEST_SECONDS, DEFAULT_REMOTE_CACHE_DIR, PUBLIC_ROOTS, AssetDeferred, copy_asset_stream
from .control_plane import private_file
from .kaggle_bridge import PlatformRejected, PlatformUnavailable
from .kaggle_public_fetch import KagglePublicFetcher
from .kaggle_task import utc_epoch
from .proxy_guard import HF_ALLOWED_DOMAINS, ProxyFetchTransport, SearchTransportError
HF_API_TIMEOUT_SEC = 12.0
_HF_RELEASE = re.compile(r"https://huggingface[.]co/(?:(datasets)/)?([\w.-]+(?:/[\w.-]+)?)/(?:tree|commit)/([0-9a-f]{40})/?", re.ASCII)
_HF_REPO = re.compile(r"https://huggingface[.]co/(?:(datasets)/)?([\w.-]+(?:/[\w.-]+)?)/?", re.ASCII)
_HF_SHORTHAND = re.compile(r"hf:(?:(datasets)/)?([\w.-]+(?:/[\w.-]+)?)/?", re.ASCII)
_SHA40 = re.compile(r"[0-9a-f]{40}", re.ASCII)
_HF_RESERVED_ROOTS = frozenset({"datasets", "models", "spaces"})
_DTYPE_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1}
_KAGGLE_REF = re.compile(r"(?:[a-z\d][a-z\d_.-]{0,127}/){2}(?:(?:[a-z\d][a-z\d_.-]{0,127}/){2})?[1-9]\d{0,9}", re.I | re.ASCII)
_RESTRICTED = re.compile(r"(?i)(?:^|[^a-z0-9])(?:nc|nd|non[- _]*commercial|no[- _]*derivatives?|research[- _]+only|private|proprietary)(?:$|[^a-z0-9])")
_PRIVATE_PART = re.compile(r"(?i)(?:^|[-_.])(?:private|truth|lockbox|sealed|holdout|grader|credentials|secrets|mapping|ground[-_]?truth|validation[-_]?lock)(?:$|[-_.])")
_NOTICE = re.compile(r"(?i)^(?:licen[cs]e|copying|notice|authors|copyright|attribution)(?:$|[._-])")
_REDIST = {"apache20", "mit", "bsd2clause", "bsd3clause", "cc0", "cc010", "ccby40", "ccby30", "unlicense", "odcby10", "pddl10"}
_LIC_MAP = {"apachelicenseversion20": "apache20", "apachelicense20": "apache20", "mitlicense": "mit", "bsd3clauselicense": "bsd3clause", "bsd2clauselicense": "bsd2clause", "cc0": "cc010", "cc0publicdomain": "cc010", "creativecommonsattribution40international": "ccby40"}
_META_ONLY, _BLIND = frozenset({".gitattributes", ".gitignore"}), Path(__file__).with_name("asset_leakage.py")
_lic_id = lambda s: _LIC_MAP.get(n := re.sub(r"[^a-z0-9]", "", str(s).casefold()), n)
_is_attr = lambda p: bool(_NOTICE.match(p.name) or p.name.lower() in ("readme", "readme.md", "readme.rst", "readme.txt"))
def automatic_rules(policy, controls=None):
    raw, ctrls = policy.get("automatic", {}), controls or {}
    if not isinstance(raw, dict) or type(raw.get("enabled", False)) is not bool:
        raise ValueError("invalid asset_policy.automatic")
    if not (raw.get("enabled", False) if ctrls.get("automatic_enabled") is None else ctrls["automatic_enabled"]):
        return None
    rem = raw.get("allow_remote_fetch", True) if ctrls.get("allow_remote_fetch") is None else ctrls["allow_remote_fetch"]
    cache = raw.get("remote_cache_dir", str(DEFAULT_REMOTE_CACHE_DIR)) if ctrls.get("remote_cache_dir") is None else ctrls["remote_cache_dir"]
    cls = raw.get("classes")
    lims = lambda ov, df: {k: v for k, d in df.items() if (v := ov.get(k, d)) and type(v) is int and v >= 1}
    defs = lims(raw, ASSET_LIMITS)
    if type(rem) is not bool or not isinstance(cache, str) or not Path(cache).is_absolute() or ".." in Path(cache).parts or not isinstance(cls, dict) or not cls or set(cls) - {"model", "dataset"} or len(defs) != len(ASSET_LIMITS):
        raise ValueError("invalid automatic asset rules")
    rcd = raw.get("require_published_before", False)
    return {**defs, "classes": {k: {**lims(c, defs), "published_before": utc_epoch(c["published_before"]) if "published_before" in c else None, "require_published_before": c.get("require_published_before", rcd), "blind": c.get("blind")} for k, c in cls.items()}, "intake_manifest": raw.get("intake_manifest"), "allow_remote_fetch": rem, "remote_cache_dir": cache}
def _check_lic(name, denied):
    if not isinstance(name, str) or _lic_id(name) in {"", "other", "unknown", "none", "custom"}:
        raise AssetDeferred("asset_license_missing")
    if _RESTRICTED.search(name) or _lic_id(name) in denied:
        raise PermissionError("asset_license_denied")
    return name
def _assert_public(meta):
    if meta.get("private") is True or meta.get("public") is False or meta.get("gated") is True:
        raise PermissionError("asset_private")
    if meta.get("gated", False) is not False:
        raise AssetDeferred("asset_custom_gate")
    if meta.get("private") is not False and meta.get("public") is not True:
        raise AssetDeferred("asset_visibility_unverified")
def _collect_hf_licenses(meta):
    card = meta.get("cardData") if isinstance(meta.get("cardData"), dict) else {}
    raw_c, out = card.get("license"), []
    if isinstance(raw_c, str) and raw_c.strip():
        out.append(raw_c.strip())
    elif isinstance(raw_c, list):
        out.extend(x.strip() for x in raw_c if isinstance(x, str) and x.strip())
    for t in (meta.get("tags") or ()):
        if isinstance(t, str) and t.startswith("license:") and (v := t.split(":", 1)[1].strip()):
            out.append(v)
    return list(dict.fromkeys(out))
def _extract_hf_license(meta, denied):
    lics = _collect_hf_licenses(meta)
    if not lics:
        raise AssetDeferred("asset_license_missing")
    primary = _check_lic(lics[0], denied)
    for extra in lics[1:]:
        _check_lic(extra, denied)
    return primary
def _preview_hf_item(meta, denied):
    lics = _collect_hf_licenses(meta)
    lic = lics[0] if lics else None
    try:
        _assert_public(meta)
        _extract_hf_license(meta, denied)
        return lic, True, None
    except (PermissionError, AssetDeferred) as exc:
        return lic, False, str(exc).split(":", 1)[0]
def _estimate_safetensors_bytes(meta):
    st = meta.get("safetensors") if isinstance(meta.get("safetensors"), dict) else None
    params = st.get("parameters") if isinstance(st, dict) and isinstance(st.get("parameters"), dict) else None
    if not params:
        return None
    total = sum(int(cnt) * _DTYPE_BYTES.get(str(dt).upper(), 2) for dt, cnt in params.items() if isinstance(cnt, int) and cnt > 0)
    return total if total > 0 else None
def _rem(deadline, cap=ASSET_REQUEST_SECONDS):
    if (r := float(deadline) - time.time()) <= 0:
        raise AssetDeferred("asset_deadline_exceeded")
    return min(float(cap), max(1.0, r))
def _origin(src):
    if not isinstance(src, str) or not (raw := src.strip()):
        raise AssetDeferred("asset_source_missing")
    if len(raw) > 2048:
        raise PermissionError("asset_source_forbidden")
    p = urlsplit(raw)
    if p.scheme != "https" or not p.hostname or p.username is not None or p.password is not None or p.query or p.fragment or p.port not in (None, 443) or "." not in p.hostname:
        raise PermissionError("asset_source_forbidden")
    with suppress(ValueError):
        ip_address(p.hostname.strip("[]"))
        raise PermissionError("asset_source_forbidden")
def _parse_hf_source(source, kind=None, *, not_local_err="asset_source_unverified"):
    if not isinstance(source, str) or not (src := source.strip()):
        raise AssetDeferred("asset_source_missing")
    if len(src) > 2048:
        raise PermissionError("asset_source_forbidden")
    if src.startswith("hf:"):
        m = _HF_SHORTHAND.fullmatch(src)
        if m is None:
            raise PermissionError("asset_source_forbidden")
        ds, repo, rev = m.group(1), m.group(2), None
    else:
        _origin(src)
        if (m := _HF_RELEASE.fullmatch(src)) is not None:
            ds, repo, rev = m.groups()
        elif (m := _HF_REPO.fullmatch(src)) is not None:
            ds, repo, rev = m.group(1), m.group(2), None
        else:
            raise AssetDeferred(not_local_err)
    parts = repo.split("/")
    if any(pt in (".", "..", "") for pt in parts) or (len(parts) == 1 and parts[0].lower() in _HF_RESERVED_ROOTS):
        raise PermissionError("asset_source_forbidden")
    inf = "dataset" if ds else "model"
    if kind is not None and kind != inf:
        raise PermissionError("asset_version_mismatch")
    return bool(ds), repo, rev, src
def search_hf_public(query="", *, kind="model", limit=10, timeout=HF_API_TIMEOUT_SEC, denied_licenses=(), fetch=None):
    if kind not in ("model", "dataset"):
        raise ValueError("kind must be 'model' or 'dataset'")
    q = str(query or "").strip()
    cap = max(1, min(10, int(10 if limit is None else limit)))
    to = min(HF_API_TIMEOUT_SEC, max(1.0, float(timeout)))
    tx = fetch or ProxyFetchTransport(allowed_domains=HF_ALLOWED_DOMAINS, anonymous=True)
    denied = {_lic_id(x) for x in (denied_licenses or ())}
    ep = "datasets" if kind == "dataset" else "models"
    exp = ["sha", "downloads", "likes", "gated", "private", "cardData", "tags", "lastModified"] + (["safetensors"] if kind == "model" else [])
    qs = (f"search={quote(q, safe='')}&" if q else "") + f"sort=downloads&direction=-1&limit={cap}&" + "&".join(f"expand[]={e}" for e in exp)
    url = f"https://huggingface.co/api/{ep}?{qs}"
    try:
        reply = tx.get(url, timeout=to, max_bytes=1024 * 1024)
        if reply.get("final_url") and urlsplit(reply["final_url"]).scheme != "https":
            raise PermissionError("asset_source_forbidden")
        body = reply["body"]
        items = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
        if not isinstance(items, list):
            raise ValueError("unexpected HF search payload")
    except PermissionError:
        raise
    except SearchTransportError as exc:
        code = "hf_search_timeout" if exc.error_code == "fetch_timeout" else (f"hf_search_http_{exc.http_status}" if exc.http_status else "hf_search_unavailable")
        raise SearchTransportError(code, code, http_status=exc.http_status or 502) from None
    except (OSError, HTTPException, TimeoutError, ValueError) as exc:
        is_to = isinstance(exc, TimeoutError)
        code = "hf_search_timeout" if is_to else "hf_search_unavailable"
        raise SearchTransportError(code, code, http_status=504 if is_to else 502) from None
    prefix = "datasets/" if kind == "dataset" else ""
    results = []
    for item in items[:cap]:
        if not isinstance(item, dict) or not (repo_id := str(item.get("id") or "").strip()):
            continue
        sha = item.get("sha") if isinstance(item.get("sha"), str) and _SHA40.fullmatch(item.get("sha")) else None
        lic, lic_ok, reason = _preview_hf_item(item, denied)
        results.append({
            "repo_id": repo_id,
            "kind": kind,
            "source": f"hf:{prefix}{repo_id}",
            "sha": sha,
            "source_url": f"https://huggingface.co/{prefix}{repo_id}" + (f"/commit/{sha}" if sha else ""),
            "license": lic,
            "license_allowed": lic_ok,
            "blocked_reason": reason,
            "downloads": item.get("downloads"),
            "likes": item.get("likes"),
            "last_modified": item.get("lastModified") or item.get("createdAt"),
            "est_size_bytes": _estimate_safetensors_bytes(item) if kind == "model" else None,
        })
    return {"ok": True, "source": "hf", "kind": kind, "query": q, "matches": len(results), "results": results}
class PublicAssetVerifier:
    def __init__(self, policy, rules, *, competition="", mounts=None, python=sys.executable, roots=PUBLIC_ROOTS, fetch=None, kaggle=None, visibility=None, account=None, approved_sources=None, forbid_patterns=()):
        self.policy, self.rules, self.competition, self.mounts, self.python, self.roots = policy, rules, competition, mounts or {}, Path(python), tuple(Path(r).resolve() for r in roots)
        self.fetch = fetch or ProxyFetchTransport(allowed_domains=HF_ALLOWED_DOMAINS, anonymous=True)
        self.kaggle, self.visibility, self.account, self.approved_sources = kaggle or KagglePublicFetcher(), visibility, account, approved_sources or {}
        self.denied, self.forbid = {_lic_id(x) for x in policy.get("denied_licenses", ())}, [re.compile(p, re.I) for p in (*policy.get("denied", ()), *(forbid_patterns or ()))]
    close = lambda self: hasattr(self.kaggle, "close") and self.kaggle.close()
    def search_hf(self, query="", *, kind="model", limit=10, timeout=HF_API_TIMEOUT_SEC):
        return search_hf_public(query, kind=kind, limit=limit, timeout=timeout, denied_licenses=self.policy.get("denied_licenses", ()), fetch=self.fetch)
    def _hf(self, source, kind, deadline):
        is_ds, repo, rev, raw_src = _parse_hf_source(source, kind)
        ep = "datasets" if is_ds else "models"
        url = f"https://huggingface.co/api/{ep}/{repo}/revision/{rev}?blobs=true" if rev is not None else f"https://huggingface.co/api/{ep}/{repo}?blobs=true"
        try:
            reply = self.fetch.get(url, timeout=_rem(deadline, HF_API_TIMEOUT_SEC), max_bytes=4 * 1024**2)
            if reply.get("final_url") and urlsplit(reply["final_url"]).scheme != "https":
                raise PermissionError("asset_source_forbidden")
            if reply.get("truncated"):
                raise ValueError("truncated HF metadata")
            body = reply["body"]
            meta = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
            if not isinstance(meta, dict):
                raise ValueError("invalid HF metadata")
        except PermissionError:
            raise
        except SearchTransportError as exc:
            if exc.http_status in (401, 403):
                raise PermissionError("asset_private") from None
            raise AssetDeferred("asset_upstream_unavailable") from None
        except (OSError, HTTPException, TimeoutError, ValueError):
            raise AssetDeferred("asset_upstream_unavailable") from None
        _assert_public(meta)
        meta_sha = meta.get("sha")
        if rev is None:
            if not isinstance(meta_sha, str) or not _SHA40.fullmatch(meta_sha):
                raise AssetDeferred("asset_source_unverified")
            sha = meta_sha
        else:
            if meta_sha is not None and meta_sha != rev:
                raise PermissionError("asset_version_mismatch")
            sha = rev
        if meta.get("id") is not None and str(meta["id"]).casefold() != repo.casefold():
            raise PermissionError("asset_version_mismatch")
        lic = _extract_hf_license(meta, self.denied)
        canonical = f"https://huggingface.co/{'datasets/' if is_ds else ''}{repo}/commit/{sha}"
        files = {}
        for s in (meta.get("siblings") or ()):
            if not isinstance(s, dict) or not isinstance(fn := s.get("rfilename"), str) or not fn or Path(fn).name in _META_ONLY:
                continue
            lfs = s.get("lfs") if isinstance(s.get("lfs"), dict) else {}
            raw_sz = lfs["size"] if "size" in lfs and type(lfs["size"]) is int else s.get("size")
            if type(raw_sz) is int and raw_sz >= 0:
                files[fn] = {"size": raw_sz, "digest": lfs.get("sha256") or s.get("blobId") or ""}
        return {"source": canonical, "requested_source": raw_src, "repo": repo, "version": sha, "license": lic, "published_at": meta.get("lastModified") or meta.get("createdAt"), "files": files}
    def _intake(self, asset_id, path):
        manifest = self.rules.get("intake_manifest")
        if manifest is None:
            return None
        try:
            received = read_object(private_file(manifest), "trusted asset intake").get("assets", {})
        except (OSError, ValueError):
            raise AssetDeferred("asset_intake_unavailable") from None
        rec = received.get(asset_id) if isinstance(received, dict) else None
        if not isinstance(rec, dict):
            return None
        _assert_public(rec)
        _origin(rec.get("source"))
        if rec.get("path") != str(path) or not rec.get("version"):
            raise PermissionError("asset_version_mismatch")
        return rec
    def _build_plan(self, asset_id, kind, source, kaggle_ref, deadline, *, path=None, intake=None):
        if kind not in self.rules["classes"] or (ap := self.policy.get("approved", {}).get(asset_id) or {}).get("league_eligible") is False:
            raise PermissionError("asset_class_or_usage_denied")
        if intake is not None:
            plan = dict(intake)
        else:
            if not self.rules.get("allow_remote_fetch", True):
                raise AssetDeferred("asset_remote_verification_disabled: remote metadata fetch disabled and no offline intake manifest")
            plan = self._hf(source, kind, deadline)
        plan["license"] = _check_lic(plan.get("license"), self.denied)
        if ap.get("license") and _lic_id(_check_lic(ap["license"], self.denied)) != _lic_id(plan["license"]):
            raise AssetDeferred("asset_license_conflict")
        cr, bef = self.rules["classes"][kind], self.rules["classes"][kind]["published_before"]
        if bef is None and (cr.get("require_published_before") or self.competition == "name-that-llm"):
            raise AssetDeferred("asset_cutoff_missing")
        if bef is not None:
            try:
                if utc_epoch(plan.get("published_at")) > bef:
                    raise PermissionError("asset_release_too_late")
            except (ValueError, TypeError, AttributeError):
                raise AssetDeferred("asset_release_date_missing") from None
        files = {k: ev for k, ev in (plan.get("files") or {}).items() if isinstance(k, str) and k and not k.startswith("/") and ".." not in Path(k).parts and Path(k).name not in _META_ONLY and isinstance(ev, dict) and type(ev.get("size")) is int and ev["size"] >= 0}
        if not files or (path is not None and any(not (path / k).is_file() for k in files)):
            raise (PermissionError("asset_incomplete") if files else AssetDeferred("asset_manifest_missing"))
        if kaggle_ref is not None and (not isinstance(kaggle_ref, str) or not _KAGGLE_REF.fullmatch(kaggle_ref.strip())):
            raise ValueError(f"invalid Kaggle reference: {kaggle_ref!r}")
        return {**plan, "kind": kind, "files": files, "kaggle_ref": kaggle_ref.strip() if kaggle_ref else None}
    def plan(self, asset_id, row, path, *, source, kaggle_ref, deadline):
        root = next((r for r in self.roots if path.is_relative_to(r)), None)
        if root is None or not path.is_absolute() or path == root or path.is_symlink() or any(_PRIVATE_PART.search(pt) for pt in path.relative_to(root).parts) or not path.resolve(strict=True).is_relative_to(root):
            raise PermissionError("asset_path_forbidden")
        intake = self._intake(asset_id, path)
        src = source or (intake or {}).get("source") or row.get("source") or row.get("provenance") or (self.policy.get("approved", {}).get(asset_id) or {}).get("provenance")
        if not isinstance(src, str) or not src.strip():
            raise AssetDeferred("asset_source_missing")
        if not src.strip().startswith("hf:"):
            _origin(src)
        if intake is not None and src != intake["source"]:
            raise AssetDeferred("asset_source_conflict")
        return self._build_plan(asset_id, row.get("kind"), src, kaggle_ref, deadline, path=path, intake=intake)
    def plan_remote(self, asset_id, kind, *, source, kaggle_ref, deadline):
        is_ds, repo, _rev, raw_src = _parse_hf_source(source, kind, not_local_err="asset_not_local")
        inf = "dataset" if is_ds else "model"
        return {**self._build_plan(asset_id, inf, raw_src, kaggle_ref, deadline), "repo": repo}
    def materialize(self, plan, slot, *, deadline, checkpoint):
        kind, repo, ver = plan["kind"], plan["repo"], plan["version"]
        (root := Path(self.rules["remote_cache_dir"]) / kind).mkdir(mode=0o755, parents=True, exist_ok=True)
        tgt, mname, exp = root / f'{repo.lower().replace("/", "+")}@{ver[:12]}', ".verified_manifest.json", dict(kind=kind, repo=repo.lower(), version=ver, upstream=plan["files"])
        with locked(root / f".{tgt.name}.lock"):
            checkpoint()
            if tgt.is_dir():
                with suppress(OSError, ValueError):
                    if (man := read_object(tgt / mname, "cache")) and all(man.get(k) == v for k, v in exp.items()) and all((tgt / n).is_file() for n in plan["files"]):
                        return tgt
                shutil.rmtree(tgt)
            if sum(e["size"] for e in plan["files"].values()) > shutil.disk_usage(root).free:
                raise PermissionError("asset_quota_exceeded")
            (scr := root / f".tmp-{slot}-{uuid4().hex}").mkdir(mode=0o755)
            try:
                vmap = {}
                for name, ev in plan["files"].items():
                    checkpoint()
                    (dst := scr / name).parent.mkdir(parents=True, exist_ok=True)
                    with dst.open("xb") as out:
                        vmap[name] = self.fetch.download(f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}/resolve/{ver}/{quote(name)}", lambda r: copy_asset_stream(r, out, ev, checkpoint), timeout=_rem(deadline))
                    dst.chmod(0o444)
                write_object(scr / mname, {**exp, "sha256": vmap})
                scr.rename(tgt)
            except PermissionError:
                raise
            except (OSError, HTTPException, SearchTransportError):
                raise AssetDeferred("asset_download_unavailable") from None
            finally:
                shutil.rmtree(scr, ignore_errors=True)
        return tgt
    def check(self, staged, plan, *, deadline):
        for name, ev in plan["files"].items():
            p = staged / name
            if any(rx.search(name) for rx in self.forbid) or (ev["size"] <= 4194304 and p.suffix.lower() in {".txt", ".json", ".py", ".yaml", ".yml", ".csv", ".jsonl", ".md"} and any(rx.search(p.read_text("utf-8", errors="replace")) for rx in self.forbid)):
                raise PermissionError("asset_usage_denied")
        if (rule := self.rules["classes"][plan["kind"]]["blind"]) is not None or plan["kind"] == "dataset":
            pub = self.mounts.get("/inputs/" + rule["mount"]) if isinstance(rule, dict) and rule.get("mount") else None
            if not isinstance(rule, dict) or not pub or not (blind := Path(pub) / rule.get("file", "")).is_file():
                raise AssetDeferred("asset_leak_check_missing")
            res = subprocess.run([str(self.python), "-I", str(_BLIND)], input=json.dumps(dict(blind=str(blind), text=rule["text_column"], id=rule["id_column"], files=[str(staged / n) for n in plan["files"] if not _is_attr(Path(n))], documents=[str(staged / n) for n in plan["files"] if _is_attr(Path(n))])), text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_rem(deadline))
            if res.returncode == 3:
                raise PermissionError("asset_target_leakage")
            if res.returncode != 0:
                raise AssetDeferred("asset_leak_check_unavailable")
        if (routes := self._native(staged, plan, deadline)):
            return routes
        cap = min(self.rules["classes"][plan["kind"]]["max_companion_bytes"], self.rules["max_companion_bytes"])
        ok = plan.get("redistributable") is True or (plan.get("redistributable") is not False and _lic_id(plan["license"]) in _REDIST)
        return dict(kaggle_route="companion", companion_max_bytes=cap) if ok and sum(f["size"] for f in plan["files"].values()) <= cap else dict(kaggle_route="local_only", kaggle_reason="no verified native reference or redistributable small original")
    retry_native = lambda self, staged, receipt, kref, *, deadline: self._native(staged, {**receipt, "kaggle_ref": str(kref).strip()}, deadline)
    def _native(self, staged, plan, deadline):
        if (ref := plan.get("kaggle_ref")) and self.visibility and self.account:
            kind = plan["kind"] + "_sources"
            with suppress(OSError, SearchTransportError, PlatformUnavailable, PlatformRejected, subprocess.SubprocessError):
                rel = self.kaggle.asset_version(ref, timeout=_rem(deadline))
                if rel.get("ref") == ref and rel.get("files") and _lic_id(_check_lic(rel.get("license"), self.denied)) == _lic_id(plan["license"]) and self.visibility(self.account, kind, ref, _rem(deadline)):
                    return dict(kaggle_route="frozen_native" if ref in (self.approved_sources.get(kind) or ()) else "round_native", kaggle_ref=ref, kaggle_source_kind=kind, kaggle_account=self.account)
        return None
