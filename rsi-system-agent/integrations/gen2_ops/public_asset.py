"""GPU16 admission for fixed public model and dataset releases."""

from http.client import HTTPException
import json
from ipaddress import ip_address
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import quote, urlsplit
from uuid import uuid4

from integrations.gen2_thin._host import locked, read_object, write_object
from integrations.gen2_thin.assets import (
    ASSET_LIMITS, ASSET_REQUEST_SECONDS, DEFAULT_REMOTE_CACHE_DIR, PUBLIC_ROOTS, AssetDeferred, copy_asset_stream,
)

from .control_plane import private_file
from .kaggle_bridge import PlatformRejected, PlatformUnavailable
from .kaggle_public_fetch import KagglePublicFetcher
from .kaggle_task import utc_epoch
from .proxy_guard import ProxyFetchTransport, SearchTransportError

_HF_RELEASE = re.compile(
    r"https://huggingface[.]co/(?:(datasets)/)?([\w.-]+(?:/[\w.-]+)?)/(?:tree|commit)/([0-9a-f]{40})/?", re.ASCII
)
_KAGGLE_REF = re.compile(r"(?:[a-z\d][a-z\d_.-]{0,127}/){2}(?:(?:[a-z\d][a-z\d_.-]{0,127}/){2})?[1-9]\d{0,9}", re.I | re.ASCII)
_RESTRICTED = re.compile(
    r"(?i)(?:^|[^a-z0-9])(?:nc|nd|non[- _]*commercial|no[- _]*derivatives?|no[- _]*derivs?|"
    r"research[- _]+only|private|proprietary)(?:$|[^a-z0-9])"
)
_RESTRICTED_TERMS = re.compile(
    r"(?i)\b(?:non[- ]commercial (?:use|purposes) only|(?:only|solely) for non[- ]commercial|"
    r"(?:commercial use|derivative works) (?:is |are )?(?:prohibited|not permitted|not allowed)|"
    r"you may not (?:use .{0,60} for commercial purposes|(?:create|distribute) derivative works))\b"
)
_PRIVATE_PART = re.compile(
    r"(?i)(?:^|[-_.])(?:private|truth|lockbox|sealed|holdout|grader|credentials|secrets|"
    r"mapping|ground[-_]?truth|validation[-_]?lock)(?:$|[-_.])"
)
_NOTICE = re.compile(r"(?i)^(?:licen[cs]e|copying|notice|authors|copyright|attribution)(?:$|[._-])")
_SHARD = re.compile(r"^(.*)-(\d+)-of-(\d+)(\.(?:safetensors|bin))$")
_REDISTRIBUTABLE = {"apache20", "mit", "bsd2clause", "bsd3clause", "cc0", "cc0publicdomain",
                    "cc010", "ccby40", "ccby30", "unlicense", "odcby10", "pddl10"}
_METADATA_ONLY = frozenset({".gitattributes", ".gitignore"})
_BLIND_SCRIPT = Path(__file__).with_name("asset_leakage.py")


def automatic_rules(policy, controls=None):
    """Validate the opt-in rules and resolve quotas once per launch."""
    raw = policy.get("automatic", {})
    if not isinstance(raw, dict) or type(raw.get("enabled", False)) is not bool:
        raise ValueError("asset_policy.automatic must be an object with a boolean enabled")
    controls = controls or {}
    enabled = controls.get("automatic_enabled")
    if not (raw.get("enabled", False) if enabled is None else enabled):
        return None
    remote = controls.get("allow_remote_fetch")
    if remote is None:
        remote = raw.get("allow_remote_fetch", True)
    cache = controls.get("remote_cache_dir")
    if cache is None:
        cache = raw.get("remote_cache_dir", str(DEFAULT_REMOTE_CACHE_DIR))
    if type(remote) is not bool or not isinstance(cache, str) or not Path(cache).is_absolute() or ".." in Path(cache).parts:
        raise ValueError("automatic assets require boolean allow_remote_fetch and an absolute remote_cache_dir")
    classes = raw.get("classes")
    if not isinstance(classes, dict) or not classes or set(classes) - {"model", "dataset"}:
        raise ValueError("automatic asset policy requires model and/or dataset class rules")

    def limits(overrides, defaults):
        result = {key: overrides.get(key, value) for key, value in defaults.items()}
        if any(type(value) is not int or value < 1 for value in result.values()):
            raise ValueError("automatic asset quotas must be positive byte counts")
        return result

    req_cutoff_default = raw.get("require_published_before", False)
    if type(req_cutoff_default) is not bool:
        raise ValueError("asset_policy.automatic.require_published_before must be a boolean")
    defaults = limits(raw, ASSET_LIMITS)
    resolved = {}
    for kind, cls in classes.items():
        if not isinstance(cls, dict):
            raise ValueError("automatic asset class rules must be objects")
        cls_limits = limits(cls, defaults)
        req_cutoff = cls.get("require_published_before", req_cutoff_default)
        if type(req_cutoff) is not bool:
            raise ValueError("automatic asset class require_published_before must be a boolean")
        before = utc_epoch(cls["published_before"]) if "published_before" in cls else None
        resolved[kind] = {
            **cls_limits,
            "published_before": before,
            "require_published_before": req_cutoff,
            "blind": cls.get("blind"),
        }
    for key in ("denied", "denied_licenses"):
        values = policy.get(key, [])
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ValueError(f"asset_policy.{key} must be a list of strings")
    return {**defaults, "classes": resolved, "intake_manifest": raw.get("intake_manifest"),
            "allow_remote_fetch": remote, "remote_cache_dir": cache}


def _license_id(license_name):
    normalized = re.sub(r"[^a-z0-9]", "", license_name.casefold())
    return {
        "apachelicenseversion20": "apache20",
        "apachelicense20": "apache20",
        "mitlicense": "mit",
        "bsd3clauselicense": "bsd3clause",
        "bsd2clauselicense": "bsd2clause",
        "isclicense": "isc",
        "cc0": "cc010",
        "cc0publicdomain": "cc010",
        "creativecommonsattribution40international": "ccby40",
    }.get(normalized, normalized)


def _check_license(license_name, denied):
    if not isinstance(license_name, str) or _license_id(license_name) in {"", "other", "unknown", "none", "custom"}:
        raise AssetDeferred("asset_license_missing: verified release has no identifiable license")
    if _RESTRICTED.search(license_name) or _license_id(license_name) in denied:
        raise PermissionError("asset_license_denied: restricted or explicitly denied license")
    return license_name


def _assert_public(metadata):
    if (metadata.get("private") is True or metadata.get("public") is False
            or metadata.get("gated") is True):
        raise PermissionError("asset_private: release is inaccessible anonymously")
    if metadata.get("gated", False) is not False:
        raise AssetDeferred("asset_custom_gate: custom terms require review")
    if metadata.get("private") is not False and metadata.get("public") is not True:
        raise AssetDeferred("asset_visibility_unverified: release publicity is missing")


def _public_path(path, root):
    """Return a readable public leaf without following links into truth or private directories."""
    if (not path.is_absolute() or path == root or not path.is_relative_to(root)
            or ".." in path.parts or any(_PRIVATE_PART.search(part) for part in path.parts)):
        raise PermissionError("asset_path_forbidden: private or out-of-scope path")
    try:
        resolved = path.resolve(strict=True)
        if resolved != path:
            raise PermissionError("asset_path_forbidden: symbolic or noncanonical path")
        for parent in (path, *path.parents):
            if not parent.is_relative_to(root):
                break
            if parent.is_dir() and parent.stat().st_mode & 0o005 != 0o005:
                raise PermissionError("asset_path_forbidden: private directory")
    except FileNotFoundError:
        raise PermissionError("asset_incomplete: a release file or shard is missing") from None
    return resolved


def _file_manifest(raw, path):
    if not isinstance(raw, dict) or not raw:
        raise AssetDeferred("asset_manifest_missing: fixed release file evidence is incomplete")
    manifest = {}
    shards = {}
    for relative, file in raw.items():
        rel = Path(relative)
        if (rel.is_absolute() or relative != rel.as_posix() or relative == "."
                or ".." in rel.parts or any(part.startswith(".") or _PRIVATE_PART.search(part) for part in rel.parts)):
            raise PermissionError("asset_path_forbidden: invalid release file path")
        size, digest = file.get("size"), file.get("digest")
        if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch(
            r"(?:[0-9a-f]{40}|[0-9a-f]{64})", digest
        ):
            raise AssetDeferred("asset_manifest_missing: file size or upstream digest is missing")
        if path is not None:
            actual = _public_path(path / rel, path) if path.is_dir() else path
            if (not path.is_dir() and len(raw) != 1) or not actual.is_file() or actual.stat().st_size != size:
                raise PermissionError("asset_version_mismatch: release file or shard size differs")
        manifest[relative] = dict(size=size, digest=digest)
        if shard := _SHARD.fullmatch(relative):
            prefix, part, total, ext = shard.groups()
            shards.setdefault((prefix, int(total), ext), set()).add(int(part))
    for (_, total, _), parts in shards.items():
        if len(parts) != total or min(parts) != 1 or max(parts) != total:
            raise PermissionError("asset_incomplete: release is missing numbered weight shards")
    return manifest


def _remaining(deadline, maximum=30):
    remaining = deadline - time.time()
    if remaining <= 0:
        raise AssetDeferred("asset_request_deadline: verification time expired")
    return min(maximum, remaining)


def _release_ref(ref, kind):
    if not isinstance(ref, str) or not _KAGGLE_REF.fullmatch(ref) or ".." in ref:
        raise ValueError("asset requires a versioned Kaggle dataset or model reference")
    if len(ref.split("/")) != (5 if kind == "model" else 3):
        raise ValueError("Kaggle reference class differs from the local asset")
    return ref


def _check_origin(source):
    if not isinstance(source, str) or not source or len(source) > 2048:
        raise ValueError("asset source must be a fixed public release URL")
    parsed = urlsplit(source)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or parsed.port not in (None, 443)):
        raise PermissionError("asset_source_forbidden: URL is outside the public fixed-release contract")
    try:
        address = ip_address(parsed.hostname)
    except ValueError:
        address = None
    if (address is not None and not address.is_global) or "." not in parsed.hostname:
        raise PermissionError("asset_source_forbidden: non-public asset source")
    return parsed


class PublicAssetVerifier:
    def __init__(self, policy, rules, *, competition, mounts, approved_sources=None,
                 account=None, visibility=None, python=sys.executable, fetch=None, kaggle=None,
                 forbid_patterns=(), roots=PUBLIC_ROOTS):
        self.policy, self.rules, self.competition = policy, rules, competition
        self.mounts, self.approved_sources = mounts, approved_sources or {}
        self.account, self.visibility = account, visibility
        self.fetch = fetch or ProxyFetchTransport(allowed_domains=("huggingface.co", "hf.co", "xethub.hf.co"))
        self.kaggle = kaggle or KagglePublicFetcher()
        self.python, self.roots = python, roots
        self.forbid = [re.compile(pattern, re.I) for pattern in forbid_patterns]
        self.denied = {_license_id(value) for value in policy.get("denied_licenses", ())}

    def close(self):
        self.kaggle.close()

    def _hf(self, source, kind, deadline):
        fixed = _HF_RELEASE.fullmatch(source)
        if fixed is None:
            raise AssetDeferred("asset_source_unverified: supply a fixed HF revision or trusted intake evidence")
        dataset, repo, version = fixed.groups()
        if any(part in (".", "..") for part in repo.split("/")) or bool(dataset) != (kind == "dataset"):
            raise PermissionError("asset_version_mismatch: source repository class or path differs")
        url = f"https://huggingface.co/api/{dataset or 'models'}/{repo}/revision/{version}?blobs=true"
        try:
            reply = self.fetch.get(url, timeout=_remaining(deadline), max_bytes=4 * 1024**2)
            doc = json.loads(reply["body"])
            if reply.get("truncated") or not isinstance(doc, dict):
                raise ValueError
            if urlsplit(reply.get("final_url", url)).scheme != "https":
                raise PermissionError("asset_source_forbidden: upstream redirected to a non-TLS URL")
        except PermissionError:
            raise
        except SearchTransportError as exc:
            if exc.http_status in (401, 403):
                raise PermissionError("asset_private: HF release is inaccessible anonymously") from None
            raise AssetDeferred("asset_source_unavailable: fixed HF revision metadata is inaccessible") from None
        except (OSError, ValueError):
            raise AssetDeferred("asset_source_unavailable: fixed HF revision metadata could not be read") from None
        _assert_public(doc)
        if doc.get("sha") != version or str(doc.get("id", "")).casefold() != repo.casefold():
            raise PermissionError("asset_version_mismatch: HF returned a different repository or revision")
        card = doc.get("cardData") or {}
        if not isinstance(card, dict):
            raise AssetDeferred("asset_license_missing: fixed release does not have license metadata")
        license_name = _check_license(card.get("license"), self.denied)
        for tag in doc.get("tags", ()):
            if isinstance(tag, str) and tag.startswith("license:") and _license_id(tag[8:]) != _license_id(license_name):
                _check_license(tag[8:], self.denied)
                raise AssetDeferred("asset_license_conflict: upstream license declarations disagree")
        files = {}
        for file in doc.get("siblings") or ():
            if not isinstance(file, dict) or not isinstance(file.get("rfilename"), str):
                raise AssetDeferred("asset_manifest_missing: invalid release file evidence")
            name = file["rfilename"]
            if Path(name).name in _METADATA_ONLY:
                continue
            if name in files:
                raise PermissionError("asset_version_mismatch: duplicate release file")
            files[name] = dict(size=file.get("size"), digest=(file.get("lfs") or {}).get("sha256", file.get("blobId")))
        return dict(source=source, version=version, license=license_name, files=files,
                    published_at=doc.get("lastModified"))

    def _intake(self, asset_id, path):
        manifest = self.rules.get("intake_manifest")
        if manifest is None:
            return None
        try:
            received = read_object(private_file(manifest), "trusted asset intake").get("assets", {})
        except (OSError, ValueError):
            raise AssetDeferred("asset_intake_unavailable: trusted intake could not be read") from None
        receipt = received.get(asset_id)
        if receipt is None:
            return None
        _assert_public(receipt)
        _check_origin(receipt.get("source"))
        if receipt.get("path") != str(path) or not receipt.get("version"):
            raise PermissionError("asset_version_mismatch: trusted intake does not bind this path and release")
        return receipt

    def plan(self, asset_id, row, path, *, source, kaggle_ref, deadline):
        kind = row.get("kind")
        if kind not in self.rules["classes"]:
            raise PermissionError("asset_class_denied: asset class is disabled by the task policy")
        root = next((root for root in self.roots if path.is_relative_to(root)), None)
        if root is None:
            raise PermissionError("asset_path_forbidden: GPU16 path is outside public storage")
        _public_path(path, root)
        intake = self._intake(asset_id, path)
        approved = self._check_approved(asset_id)
        source = source or (intake or {}).get("source") or row.get("source") or approved.get("provenance")
        if not source:
            raise AssetDeferred("asset_source_missing: supply --source with a fixed public release URL")
        _check_origin(source)
        if intake and source != intake["source"]:
            raise AssetDeferred("asset_source_conflict: supplied source differs from trusted intake")
        plan = self._release_plan(asset_id, kind, source, kaggle_ref, deadline, intake)
        plan["files"] = _file_manifest(plan.get("files"), path)
        return plan

    def _check_approved(self, asset_id):
        approved = self.policy.get("approved", {}).get(asset_id) or {}
        if approved.get("league_eligible") is False:
            raise PermissionError("asset_usage_denied: frozen policy rejects competition use")
        if approved.get("license"):
            _check_license(approved["license"], self.denied)
        return approved

    def _release_plan(self, asset_id, kind, source, kaggle_ref, deadline, intake=None):
        if kind not in self.rules["classes"]:
            raise PermissionError("asset_class_denied: asset class is disabled by the task policy")
        approved = self._check_approved(asset_id)
        plan = dict(intake or self._hf(source, kind, deadline))
        plan["license"] = _check_license(plan.get("license"), self.denied)
        if approved.get("license") and _license_id(approved["license"]) != _license_id(plan["license"]):
            raise AssetDeferred("asset_license_conflict: frozen policy and upstream evidence disagree")
        cls_rule = self.rules["classes"][kind]
        before = cls_rule["published_before"]
        # External NTL task packs under ~/.local/state/gen2-tasks/ do not yet declare
        # require_published_before=true; keep the legacy fallback until those packs migrate.
        if before is None and (cls_rule.get("require_published_before") or self.competition == "name-that-llm"):
            raise AssetDeferred("asset_cutoff_missing: task policy requires a class release cutoff")
        if before is not None:
            try:
                published = utc_epoch(plan.get("published_at"))
            except (ValueError, TypeError, AttributeError):
                raise AssetDeferred("asset_release_date_missing: version publication date is unverified") from None
            if published > before:
                raise PermissionError("asset_release_too_late: version is newer than the task cutoff")
        plan["kind"] = kind
        plan["kaggle_ref"] = _release_ref(kaggle_ref, kind) if kaggle_ref is not None else (
            _release_ref(intake["kaggle_ref"], kind) if intake and intake.get("kaggle_ref") else None
        )
        plan["attested_kaggle_ref"] = (intake or {}).get("kaggle_ref")
        return plan

    def plan_remote(self, asset_id, kind, *, source, kaggle_ref, deadline):
        _check_origin(source)
        fixed = _HF_RELEASE.fullmatch(source)
        if fixed is None:
            raise AssetDeferred("asset_not_local: remote fetch requires a fixed Hugging Face commit URL")
        dataset, repo, version = fixed.groups()
        inferred = "dataset" if dataset else "model"
        if kind is not None and kind != inferred:
            raise PermissionError("asset_version_mismatch: source repository class differs")
        plan = self._release_plan(asset_id, inferred, source, kaggle_ref, deadline)
        plan["files"] = _file_manifest(plan["files"], None)
        plan["repo"] = repo
        return plan

    def materialize(self, plan, slot, *, deadline, checkpoint):
        kind, repo, version = plan["kind"], plan["repo"], plan["version"]
        root = Path(self.rules["remote_cache_dir"]) / kind
        root.mkdir(mode=0o755, parents=True, exist_ok=True)
        target = root / f'{repo.lower().replace("/", "+")}@{version[:12]}'
        manifest_name = ".verified_manifest.json"
        expected = dict(kind=kind, repo=repo.lower(), version=version, upstream=plan["files"])
        with locked(root / f".{target.name}.lock"):
            checkpoint()
            if target.is_dir():
                if self._cache_valid(target, manifest_name, expected, checkpoint):
                    return target
                shutil.rmtree(target)
            size = sum(evidence["size"] for evidence in plan["files"].values())
            if size > shutil.disk_usage(root).free:
                raise PermissionError("asset_quota_exceeded: remote cache disk space")
            scratch = root / f".tmp-{slot}-{uuid4().hex}"
            scratch.mkdir(mode=0o755)
            try:
                verified = {}
                for name, evidence in plan["files"].items():
                    checkpoint()
                    dest = scratch / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    prefix = "datasets/" if kind == "dataset" else ""
                    url = f"https://huggingface.co/{prefix}{repo}/resolve/{version}/{quote(name)}"
                    with dest.open("xb") as out:
                        verified[name] = self.fetch.download(
                            url, lambda response: copy_asset_stream(response, out, evidence, checkpoint),
                            timeout=_remaining(deadline),
                        )
                    dest.chmod(0o444)
                write_object(scratch / manifest_name, {**expected, "sha256": verified})
                # The Host runs with umask 077, but verified cache directories must be traversable.
                for directory in (scratch, *scratch.rglob("*")):
                    if directory.is_dir():
                        directory.chmod(0o755)
                checkpoint()
                scratch.rename(target)
            except (OSError, HTTPException, SearchTransportError) as exc:
                if isinstance(exc, PermissionError):
                    raise
                raise AssetDeferred("asset_download_unavailable: fixed release download was interrupted") from None
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
        return target

    @staticmethod
    def _cache_valid(target, manifest_name, expected, checkpoint):
        try:
            manifest = read_object(target / manifest_name, "verified asset cache")
            if any(manifest.get(key) != value for key, value in expected.items()):
                return False
            files = _file_manifest(expected["upstream"], target)
            verified = manifest["sha256"]
            for name, evidence in files.items():
                digest = verified[name]
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    return False
                with (target / name).open("rb") as stream:
                    if copy_asset_stream(stream, None, evidence, checkpoint) != digest:
                        return False
        except AssetDeferred:
            raise
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return True

    def _leakage(self, staged, plan, deadline):
        rule = self.rules["classes"][plan["kind"]]["blind"]
        if rule is None and plan["kind"] == "dataset":
            raise AssetDeferred("asset_leak_check_missing: dataset class has no blind-input check")
        if rule is None:
            return
        if not isinstance(rule, dict) or not all(isinstance(rule.get(key), str) and rule[key]
                for key in ("mount", "file", "text_column", "id_column")):
            raise AssetDeferred("asset_leak_check_missing: blind text and ID inputs are not configured")
        public = self.mounts.get("/inputs/" + rule["mount"])
        if public is None:
            raise AssetDeferred("asset_leak_check_missing: blind input is not mounted for research")
        try:
            blind = _public_path(Path(public) / rule["file"], Path(public))
            if not blind.is_file():
                raise ValueError
            documents, data = [], []
            for name in plan["files"]:
                selected = documents if _is_attribution(Path(name)) else data
                selected.append(str(staged / name))
            task = dict(blind=str(blind), text=rule["text_column"], id=rule["id_column"],
                        files=data, documents=documents)
            result = subprocess.run([str(self.python), "-I", str(_BLIND_SCRIPT)], input=json.dumps(task),
                                    text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=_remaining(deadline, ASSET_REQUEST_SECONDS))
        except PermissionError:
            raise
        except (ValueError, OSError, subprocess.SubprocessError):
            raise AssetDeferred("asset_leak_check_unavailable: blind input or dataset could not be scanned") from None
        if result.returncode == 3:
            raise PermissionError("asset_target_leakage: exact overlap with blind texts or IDs")
        if result.returncode != 0:
            raise AssetDeferred("asset_leak_check_unavailable: dataset format or blind input could not be scanned")

    def check(self, staged, plan, *, deadline):
        for name, evidence in plan["files"].items():
            path = staged / name
            if any(pattern.search(name) for pattern in self.forbid):
                raise PermissionError("asset_usage_denied: competition forbid pattern found")
            if path.name.endswith((".safetensors.index.json", ".bin.index.json")):
                index = read_object(path, "checkpoint index")
                weights = index.get("weight_map")
                if not isinstance(weights, dict) or not weights or any(
                    not isinstance(shard, str) or (Path(name).parent / shard).as_posix() not in plan["files"]
                    for shard in weights.values()
                ):
                    raise PermissionError("asset_incomplete: checkpoint index references missing shards")
            if (_is_attribution(path) or path.suffix.lower() in {".txt", ".json", ".jinja", ".py", ".yaml", ".yml",
                    ".csv", ".tsv", ".jsonl"}) and evidence["size"] <= 4 * 1024**2:
                body = path.read_text(encoding="utf-8", errors="replace")
                if _NOTICE.match(path.name) and _RESTRICTED_TERMS.search(body):
                    raise PermissionError("asset_license_denied: release terms prohibit the intended use")
                if any(pattern.search(body) for pattern in self.forbid):
                    raise PermissionError("asset_usage_denied: competition forbid pattern found")
        self._leakage(staged, plan, deadline)
        routes = self._native(staged, plan, deadline)
        if routes:
            return routes
        limits = self.rules["classes"][plan["kind"]]
        cap = min(limits["max_companion_bytes"], self.rules["max_companion_bytes"])
        permitted = plan.get("redistributable") is True or (
            plan.get("redistributable") is not False and _license_id(plan["license"]) in _REDISTRIBUTABLE
        )
        if permitted and sum(file["size"] for file in plan["files"].values()) <= cap:
            return dict(kaggle_route="companion", companion_max_bytes=cap)
        return dict(kaggle_route="local_only", kaggle_reason="no verified native reference or redistributable small original")

    def retry_native(self, staged, receipt, kaggle_ref, *, deadline):
        ref = _release_ref(kaggle_ref, receipt["kind"])
        try:
            return self._native(staged, {**receipt, "kaggle_ref": ref}, deadline)
        except (AssetDeferred, PermissionError):
            # Failure to verify the platform source leaves the published local release usable.
            return None

    def _native(self, staged, plan, deadline):
        ref = plan["kaggle_ref"]
        if not ref:
            return None
        kind = plan["kind"] + "_sources"
        try:
            release = self.kaggle.asset_version(ref, timeout=_remaining(deadline))
        except PermissionError:
            raise
        except (OSError, SearchTransportError, subprocess.SubprocessError):
            return None
        if release.get("ref") != ref or not release.get("files"):
            return None
        lic = _check_license(release.get("license"), self.denied)
        if _license_id(lic) != _license_id(plan["license"]):
            raise AssetDeferred("asset_license_conflict: Kaggle and original release license evidence disagrees")
        original = plan["files"]
        native = {item["name"]: item for item in release["files"]}
        if len(native) != len(release["files"]):
            return None
        checksummed = all(item.get("sha256") and item["sha256"] == original.get(name, {}).get("digest")
                          for name, item in native.items() if not _is_attribution(Path(name)))
        kaggle_url = f"https://www.kaggle.com/{'models' if kind == 'model_sources' else 'datasets'}/{ref}"
        readme = staged / "README.md"
        link_end = r'(?=$|[\s\])"\x27<>#?])'
        linked = (readme.is_file() and readme.stat().st_size <= 4 * 1024**2
                  and re.search(re.escape(kaggle_url) + link_end, readme.read_text(), re.I)
                  and re.search(re.escape(plan["source"]) + link_end, str(release.get("description") or ""), re.I))
        attested = plan.get("attested_kaggle_ref") == ref
        original_payload = {name: file["size"] for name, file in original.items() if not _is_attribution(Path(name))}
        native_payload = {name: item.get("size", item.get("totalBytes")) for name, item in native.items()
                          if not _is_attribution(Path(name))}
        if (not original_payload or original_payload != native_payload or not (checksummed or linked or attested)
                or (not attested and release.get("license_version") != int(ref.rsplit("/", 1)[1]))):
            return None
        frozen = ref in (self.approved_sources.get(kind) or ())
        if not self.visibility or not self.account:
            return None
        try:
            visible = self.visibility(self.account, kind, ref, _remaining(deadline))
        except (PlatformUnavailable, PlatformRejected, OSError):
            return None
        if not visible:
            return None
        return dict(kaggle_route="frozen_native" if frozen else "round_native",
                    kaggle_ref=ref, kaggle_source_kind=kind, kaggle_account=self.account)


def _is_attribution(path):
    return bool(_NOTICE.match(path.name) or path.name.lower() in ("readme", "readme.md", "readme.rst", "readme.txt"))
