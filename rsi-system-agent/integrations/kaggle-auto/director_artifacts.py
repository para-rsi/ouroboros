"""Frozen run inputs, delivery artifacts, and per-run identity caching."""

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile


LARGE_WORKSPACE_FILE_BYTES = 64 * 1024 * 1024


def _file_sha256_full(path):
    try:
        target = Path(path)
        if not target.is_file():
            return None
        digest = hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda: stream.read(65536), b''):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _file_sha256_prefix(path):
    full = _file_sha256_full(path)
    return full[:16] if full else None


_EXCLUDED_BUNDLE_NAMES = frozenset({
    '.git', '.venv', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.agent-home', '.agents', '.claude', '.codex', '.engine',
    'artifacts', 'control', 'RETURN.json', 'TASK.json', '.mcp.json', 'SAVE.json',
    'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json',
    'MID.json', 'MID_FEEDBACK.json',
})


def _bundle_dir_stat_sig(bundle_dir):
    """Fast metadata-only tree signature (zero file reads) detecting in-place edits inside a bundle dir."""
    try:
        root = Path(bundle_dir).resolve()
        if not root.is_dir():
            return None
        digest = hashlib.sha256()
        for p in sorted(root.rglob('*')):
            rel_parts = p.relative_to(root).parts
            if any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                continue
            if p.is_symlink():
                try:
                    if not p.resolve(strict=False).is_relative_to(root):
                        continue
                except OSError:
                    continue
            if not p.is_file():
                continue
            st = p.stat()
            digest.update(
                f'{p.relative_to(root).as_posix()}\0{st.st_ino}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_ctime_ns}\0'.encode('utf-8')
            )
        return digest.hexdigest()
    except OSError:
        return None


def _type_b_dir_selected_stat_sig(target_dir, submission_filename=None):
    """Fast metadata signature for the actual Type B file selected inside `target_dir` (including read-only CSV symlinks)."""
    try:
        root = Path(target_dir).resolve()
        if not root.is_dir():
            return None
        probe_names = (
            [submission_filename] if submission_filename
            else ['submission.csv', 'submission.parquet', 'submission.zip']
        )
        for name in probe_names:
            sub = root / name
            if sub.is_file():
                st = sub.stat()
                resolved = str(sub.resolve(strict=False))
                return hashlib.sha256(
                    f'type_b\0{name}\0{resolved}\0{st.st_ino}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_ctime_ns}\0'.encode('utf-8')
                ).hexdigest()
        return 'type_b:none'
    except OSError:
        return None


def _bundle_dir_sha256(bundle_dir):
    """Match Host rsi_ml.mid_publisher._compute_bundle_fingerprint byte-for-byte."""
    try:
        root = Path(bundle_dir).resolve()
        if not root.is_dir():
            return None
        digest = hashlib.sha256()
        for p in sorted(root.rglob('*')):
            rel_parts = p.relative_to(root).parts
            if any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                continue
            if p.is_symlink():
                try:
                    if not p.resolve(strict=False).is_relative_to(root):
                        continue
                except OSError:
                    continue
            if not p.is_file():
                continue
            digest.update(p.relative_to(root).as_posix().encode('utf-8'))
            digest.update(b'\0')
            with p.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            digest.update(b'\0')
        return digest.hexdigest()
    except OSError:
        return None


def _bundle_zip_sha256(zip_path):
    """Compute Host-identical bundle directory fingerprint from a frozen Type C .zip without unpacking."""
    try:
        target = Path(zip_path)
        if not target.is_file() or target.suffix.lower() != '.zip':
            return None
        with zipfile.ZipFile(target, 'r') as zf:
            members = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                # Skip symlinks stored inside zip archives (Unix mode S_IFLNK = 0o120000).
                if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    continue
                raw_parts = tuple(part for part in info.filename.replace('\\', '/').split('/') if part and part != '.')
                if not raw_parts or '..' in raw_parts:
                    continue
                members.append((raw_parts, info))
            if not members:
                return None
            all_paths = {parts for parts, _ in members}
            has_root_km = ('kernel-metadata.json',) in all_paths or ('notebook', 'kernel-metadata.json') in all_paths
            strip_prefix = False
            if not has_root_km:
                tops = {parts[0] for parts, _ in members}
                if len(tops) == 1 and all(len(parts) >= 2 for parts, _ in members):
                    top = next(iter(tops))
                    if (top, 'kernel-metadata.json') in all_paths or (top, 'notebook', 'kernel-metadata.json') in all_paths:
                        strip_prefix = True
            filtered = []
            for parts, info in members:
                rel_parts = parts[1:] if strip_prefix else parts
                if not rel_parts or any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                    continue
                filtered.append((rel_parts, info))
            if not filtered:
                return None
            # Sort by path parts tuple to match Path.rglob('*') ordering identically.
            filtered.sort(key=lambda item: item[0])
            digest = hashlib.sha256()
            for rel_parts, info in filtered:
                digest.update('/'.join(rel_parts).encode('utf-8'))
                digest.update(b'\0')
                with zf.open(info, 'r') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                digest.update(b'\0')
            return digest.hexdigest()
    except (OSError, zipfile.BadZipFile):
        return None


def _freeze_bundle_dir_to_zip(src_dir, target_zip, *, allow_readonly_symlinks=False, forbidden_symlink_roots=()):
    """Freeze a Type C bundle directory into a deterministic submittable .zip matching _bundle_dir_sha256."""
    root = Path(src_dir).resolve()
    if not root.is_dir():
        raise ValueError(f'Bundle directory does not exist: {src_dir}')
    forbidden = [Path(p).resolve() for p in (forbidden_symlink_roots or ())]
    target_zip = Path(target_zip)
    target_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_zip.with_name(f'.{target_zip.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp')
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(root.rglob('*')):
                rel_parts = p.relative_to(root).parts
                if any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                    continue
                if p.is_symlink():
                    try:
                        resolved = p.resolve(strict=False)
                    except OSError:
                        continue
                    if any(resolved.is_relative_to(fb) for fb in forbidden):
                        raise ValueError(f'Symlink targets forbidden root: {p}')
                    if not resolved.is_relative_to(root):
                        if allow_readonly_symlinks:
                            continue
                        raise ValueError(f'External symlink inside bundle directory: {p}')
                if not p.is_file():
                    continue
                arcname = p.relative_to(root).as_posix()
                info = zipfile.ZipInfo(filename=arcname, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, p.read_bytes())
        tmp.chmod(0o400)
        os.replace(tmp, target_zip)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target_zip


def _delivery_artifact_info(path, submission_filename=None, *, is_kernels_only=False):
    """Resolve the default deliverable filename and full SHA-256 for a file, Type C bundle dir/zip, or delivery.zip."""
    if not path:
        return {'file': None, 'sha256': None}
    target = Path(path)
    if not target.exists():
        return {'file': None, 'sha256': None}
    probe_names = (
        [submission_filename] if submission_filename
        else ['submission.csv', 'submission.parquet', 'submission.zip']
    )
    if target.is_dir():
        if is_kernels_only:
            return {'file': target.name, 'sha256': _bundle_dir_sha256(target)}
        for name in probe_names:
            sub = target / name
            if sub.is_file():
                return {'file': name, 'sha256': _file_sha256_full(sub)}
        return {'file': target.name, 'sha256': None}
    if target.suffix.lower() == '.zip':
        if is_kernels_only:
            z_sha = _bundle_zip_sha256(target)
            if z_sha:
                return {'file': target.name, 'sha256': z_sha}
        try:
            with zipfile.ZipFile(target, 'r') as zf:
                names = [n for n in zf.namelist() if not n.endswith('/')]
                chosen = None
                for want in probe_names:
                    if want == target.name and want.endswith('.zip'):
                        continue
                    if want in names:
                        chosen = want
                        break
                    matches = [n for n in names if n.rsplit('/', 1)[-1] == want]
                    if matches:
                        chosen = matches[0]
                        break
                if chosen:
                    return {'file': chosen, 'sha256': hashlib.sha256(zf.read(chosen)).hexdigest()}
        except (OSError, zipfile.BadZipFile):
            pass
        return {'file': target.name, 'sha256': _file_sha256_full(target)}
    return {'file': target.name, 'sha256': _file_sha256_full(target)}


def _zip_find_member_by_sha256(zip_path, target_sha256):
    """Find a member inside a delivery.zip whose bytes match target_sha256."""
    if not zip_path or not target_sha256:
        return None
    target = Path(zip_path)
    if not target.is_file() or target.suffix.lower() != '.zip':
        return None
    want = str(target_sha256).lower()
    try:
        with zipfile.ZipFile(target, 'r') as zf:
            for name in zf.namelist():
                if name.endswith('/'):
                    continue
                if hashlib.sha256(zf.read(name)).hexdigest().lower() == want:
                    return name
    except (OSError, zipfile.BadZipFile):
        return None
    return None


def snapshot(
    source,
    destination,
    workspace_copy=False,
    *,
    large_file_bytes=LARGE_WORKSPACE_FILE_BYTES,
    allow_readonly_symlinks=False,
    forbidden_symlink_roots=(),
):
    """Freeze small research inputs, excluding environments and Git internals."""
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        return
    forbidden = [Path(r).resolve() for r in (forbidden_symlink_roots or ()) if r]
    excluded = {'.git', '.venv', '__pycache__'}
    if workspace_copy:
        excluded |= {'control', 'artifacts', 'RETURN.json', 'TASK.json', '.mcp.json',
                     'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json', 'SAVE.json',
                     '.agents', '.agent-home', '.engine', '.claude', '.codex',
                     'MID.json', 'MID_FEEDBACK.json'}
    readonly_linked = set()

    def copy_workspace_entry(src, dst):
        src_path = Path(src)
        if workspace_copy and src_path.is_file() and not src_path.is_symlink():
            try:
                st = src_path.stat()
                if st.st_size >= large_file_bytes:
                    if st.st_mode & 0o222:
                        src_path.chmod((st.st_mode & ~0o222) | 0o400)
                        st = src_path.stat()
                    if (st.st_mode & 0o222) == 0:
                        os.link(src, dst)
                        readonly_linked.add(Path(dst).resolve())
                        return dst
            except OSError:
                pass
        return shutil.copy2(src, dst)

    source_resolved = source.resolve()

    def ignore(folder, names):
        ignored = excluded & set(names)
        if workspace_copy and Path(folder) == source:
            ignored |= {n for n in names if n.endswith(('_REQUEST.json', '_RESPONSE.json'))}
            if 'data' in names and (Path(folder) / 'data').is_symlink():
                ignored.add('data')
        for name in set(names) - ignored:
            entry = Path(folder) / name
            if entry.is_symlink():
                link_target = os.readlink(entry)
                if allow_readonly_symlinks:
                    resolved = entry.resolve(strict=False)
                    if not resolved.exists():
                        raise ValueError('Broken symlink in snapshot source: ' + str(entry))
                    if any(resolved.is_relative_to(f) for f in forbidden):
                        raise ValueError('Symlink targets forbidden root: ' + str(entry))
                    continue
                if workspace_copy and not os.path.isabs(link_target):
                    try:
                        resolved = (entry.parent / link_target).resolve(strict=False)
                        if resolved.is_relative_to(source_resolved):
                            continue
                    except OSError:
                        pass
                raise ValueError('Put data/model symlinks in explicit readonly_paths: ' + str(entry))
        return ignored
    destination.parent.mkdir(parents=True, exist_ok=True)
    preserve_links = bool(workspace_copy or allow_readonly_symlinks)
    with tempfile.TemporaryDirectory(prefix='input-copy-', dir=destination.parent) as staging:
        candidate = Path(staging) / 'complete'
        shutil.copytree(source, candidate, ignore=ignore, symlinks=preserve_links,
                        copy_function=copy_workspace_entry if workspace_copy else shutil.copy2)
        # Owned copies must be writable even when the source snapshot is not,
        # except large immutable files hardlinked from an upstream workspace.
        # Rewrite relative external symlinks to absolute targets so later re-snapshots stay valid.
        for copied in candidate.rglob('*'):
            if copied.is_symlink():
                if allow_readonly_symlinks:
                    rel = copied.relative_to(candidate)
                    orig = source_resolved / rel
                    if orig.is_symlink() and not os.path.isabs(os.readlink(orig)):
                        resolved = orig.resolve(strict=False)
                        if resolved.exists() and not resolved.is_relative_to(source_resolved):
                            copied.unlink()
                            copied.symlink_to(resolved)
                continue
            if copied.is_file() and copied.resolve() in readonly_linked:
                continue
            copied.chmod(copied.stat().st_mode | 0o200)
        candidate.chmod(candidate.stat().st_mode | 0o200)
        candidate.rename(destination)


def _is_frozen_readonly(path, run_root=None):
    target = Path(path)
    if not target.is_file() or (target.stat().st_mode & 0o222) != 0:
        return False
    if run_root is None:
        return True
    resolved = target.resolve()
    root = Path(run_root).resolve()
    return resolved.is_relative_to(root / 'evaluations') or resolved.is_relative_to(root / 'candidates')


def freeze_file(source, target, *, run_root=None):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if os.path.samefile(source, target):
            return target
        target.unlink()
    if _is_frozen_readonly(source, run_root=run_root):
        try:
            os.link(source, target)
            return target
        except OSError:
            pass
    shutil.copyfile(source, target)
    target.chmod(0o400)
    return target


def freeze_candidate(candidate, folder, *, run_root=None):
    """Keep the scored file and its full bundle together for later inheritance."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    frozen=dict(candidate)
    for field in ('path','delivery_path'):
        if not candidate.get(field):
            continue
        source=Path(candidate[field]);name=source.name
        if field=='delivery_path' and name==Path(candidate['path']).name:
            name='delivery-'+name
        target=folder/name
        freeze_file(source, target, run_root=run_root)
        frozen[field]=str(target)
    return frozen


def _artifact_cache(controller):
    cache = getattr(controller, '_artifact_info_cache', None)
    if cache is None:
        cache = {}
        controller._artifact_info_cache = cache
    return cache


def _cached_file_sha256(controller, path):
    if not path:
        return None
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    if not p.is_file():
        return None
    key = ('file', str(p.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    cache = controller._artifact_cache()
    if key not in cache:
        cache[key] = _file_sha256_full(p)
    return cache[key]


def _cached_delivery_artifact_info(controller, path, submission_filename=None, *, rec=None, is_kernels_only=False):
    if not path:
        return {'file': None, 'sha256': None}
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return {'file': None, 'sha256': None}
    res_str = str(p.resolve())
    is_k = bool(is_kernels_only)
    # For directories, include a metadata-only signature matching the exact bytes hashed by _delivery_artifact_info:
    # Type C hashes the bundle tree (excluding external symlinks), while Type B hashes the selected submission file (including symlinks).
    if p.is_dir():
        tree_sig = _bundle_dir_stat_sig(p) if is_k else _type_b_dir_selected_stat_sig(p, submission_filename)
    else:
        tree_sig = None
    # Reuse persisted delivery_identity on candidate record when full stat/tree signature matches.
    if isinstance(rec, dict):
        saved_id = rec.get('delivery_identity')
        if (isinstance(saved_id, dict)
                and saved_id.get('path') == res_str
                and saved_id.get('ino') == st.st_ino
                and saved_id.get('size') == st.st_size
                and saved_id.get('mtime_ns') == st.st_mtime_ns
                and saved_id.get('ctime_ns') == st.st_ctime_ns
                and saved_id.get('tree_sig') == tree_sig
                and saved_id.get('submission_filename') == submission_filename
                and bool(saved_id.get('is_kernels_only')) == is_k):
            return {'file': saved_id.get('file'), 'sha256': saved_id.get('sha256')}
    key = ('deliv', res_str, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, tree_sig, submission_filename, is_k)
    cache = controller._artifact_cache()
    if key not in cache:
        cache[key] = _delivery_artifact_info(p, submission_filename, is_kernels_only=is_k)
    info = cache[key]
    if isinstance(rec, dict):
        rec['delivery_identity'] = {
            'path': res_str,
            'ino': st.st_ino,
            'size': st.st_size,
            'mtime_ns': st.st_mtime_ns,
            'ctime_ns': st.st_ctime_ns,
            'tree_sig': tree_sig,
            'submission_filename': submission_filename,
            'is_kernels_only': is_k,
            'file': info['file'],
            'sha256': info['sha256'],
        }
    return info


def _cached_zip_find_member_by_sha256(controller, zip_path, target_sha256):
    if not zip_path or not target_sha256:
        return None
    p = Path(zip_path)
    try:
        st = p.stat()
    except OSError:
        return None
    if not p.is_file() or p.suffix.lower() != '.zip':
        return None
    key = ('zip_member', str(p.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, str(target_sha256).lower())
    cache = controller._artifact_cache()
    if key not in cache:
        cache[key] = _zip_find_member_by_sha256(p, target_sha256)
    return cache[key]


def freeze_selection(run_root, selected_path, *, zip_member_override, scored_sha256,
                     is_competition, allow_readonly_symlinks, forbidden_symlink_roots):
    # Freeze selected bytes before any final evaluator may read them.
    if zip_member_override and Path(selected_path).is_file() and Path(selected_path).suffix.lower() == '.zip':
        target = run_root / 'selected' / Path(zip_member_override).name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        with zipfile.ZipFile(selected_path, 'r') as zf:
            target.write_bytes(zf.read(zip_member_override))
        target.chmod(0o400)
    elif Path(selected_path).is_dir():
        if is_competition:
            target = run_root / 'selected' / (Path(selected_path).name + '.zip')
            if target.exists():
                target.unlink()
            _freeze_bundle_dir_to_zip(
                selected_path,
                target,
                allow_readonly_symlinks=allow_readonly_symlinks,
                forbidden_symlink_roots=forbidden_symlink_roots,
            )
            scored_sha = (scored_sha256 or '').lower()
            frozen_sha = (_bundle_zip_sha256(target) or '').lower()
            if scored_sha and frozen_sha and frozen_sha != scored_sha:
                target.unlink(missing_ok=True)
                raise ValueError(
                    f'Frozen Type C ZIP fingerprint ({frozen_sha[:12]}) does not match verified scored '
                    f'bundle fingerprint ({scored_sha[:12]})'
                )
        else:
            target = run_root / 'selected' / Path(selected_path).name
            if target.exists():
                shutil.rmtree(target)
            snapshot(selected_path, target, allow_readonly_symlinks=allow_readonly_symlinks,
                     forbidden_symlink_roots=forbidden_symlink_roots)
    else:
        target = run_root / 'selected' / Path(selected_path).name
        freeze_file(selected_path, target, run_root=run_root)
    return target
