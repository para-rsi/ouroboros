"""Rank candidates and resolve the actual deliveries behind public scores."""

import json
import math
from pathlib import Path

from rsi_agent.bridge import read_json
from rsi_agent.director_artifacts import _bundle_dir_sha256, _bundle_zip_sha256


def _mid_public_score_map(controller):
    scores = dict(controller.state.get('mid_public_scores') or {})
    fb_path = controller.root / 'live' / 'MID_FEEDBACK.json'
    if fb_path.is_file():
        try:
            for row in (read_json(fb_path).get('items') or []):
                if row.get('public_score') is not None:
                    val = float(row['public_score'])
                    key = f"{row.get('task_id')}::{row.get('candidate')}"
                    scores[key] = val
                    if row.get('candidate_record_id'):
                        scores[f"rec::{row['candidate_record_id']}"] = val
        except (OSError, ValueError, TypeError):
            pass
    return scores


def _candidate_public_score(controller, tid, rec_id=None, scores=None):
    score_map = controller._mid_public_score_map() if scores is None else scores
    if not score_map:
        return None
    exact_keys = []
    if rec_id:
        exact_keys.extend([f'rec::{rec_id}', f'{tid}::{rec_id}', f"{tid}::{str(rec_id).replace(':', '-')}"])
    for k in exact_keys:
        val = score_map.get(k)
        if type(val) in (int, float) and math.isfinite(val):
            return float(val)
    # Only allow exact `tid::tid` fallback when rec_id itself equals tid (unversioned legacy record).
    # Never match arbitrary unversioned aliases `tid::<other>` that may refer to a different artifact!
    if (not rec_id) or rec_id == tid:
        direct = score_map.get(f'{tid}::{tid}')
        if type(direct) in (int, float) and math.isfinite(direct):
            return float(direct)
    return None


def _submission_filename(controller):
    explicit = (controller.config.get('mid_submissions') or {}).get('submission_filename')
    if explicit:
        return str(explicit)
    for rec in controller.state.get('candidates', []):
        dv_res = ((rec.get('return') or {}).get('delivery_validation') or {}).get('results')
        if isinstance(dv_res, dict) and isinstance(dv_res.get('upload_member'), str) and dv_res['upload_member']:
            return dv_res['upload_member']
    return None


def _is_kernels_only_competition(controller):
    return bool((controller.config.get('mid_submissions') or {}).get('is_kernels_only'))


def _resolve_startpoint_baseline_paths(controller):
    """Resolve exact baseline (dev_file, delivery_path, delivery_file_name) matching competition contract."""
    sp = controller.root / 'inputs/startpoint'
    if not sp.exists():
        return None
    mid_cfg = controller.config.get('mid_submissions') or {}
    is_kernels = bool(mid_cfg.get('is_kernels_only'))
    if is_kernels:
        if not (sp / 'kernel-metadata.json').is_file():
            return None
        return {'dev_file': sp, 'delivery_path': sp, 'delivery_file': sp.name, 'kind': 'type_c_bundle'}

    # Direct-submission contract: locate concrete submission artifact (never silently accept bare directory).
    sub_name = controller._submission_filename()
    probe_order = []
    if sub_name:
        probe_order.append(sub_name)
    for cand_name in ('submission.csv', 'submission.parquet', 'submission.zip', 'delivery.zip'):
        if cand_name not in probe_order:
            probe_order.append(cand_name)

    deliv = None
    for name in probe_order:
        candidate_p = sp / name
        if candidate_p.is_file() and candidate_p.stat().st_size > 0:
            deliv = candidate_p
            break
    if deliv is None:
        return None

    dev_file = deliv
    for dev_name in ('dev_oof.csv', 'dev_oof.npz', 'dev_oof.parquet'):
        dp = sp / dev_name
        if dp.is_file() and dp.stat().st_size > 0:
            dev_file = dp
            break
    return {'dev_file': dev_file, 'delivery_path': deliv, 'delivery_file': deliv.name, 'kind': 'direct_file'}


def _mid_ledger_receipts(controller):
    ledger_path = controller.root / 'control' / 'MID_LEDGER.json'
    if not ledger_path.is_file():
        return []
    try:
        st = ledger_path.stat()
        cache = controller._artifact_cache()
        key = ('mid_ledger', str(ledger_path.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if key in cache:
            return cache[key]
        raw = read_json(ledger_path)
    except (OSError, ValueError, TypeError):
        return []
    items = raw.get('items') if isinstance(raw, dict) else None
    if not isinstance(items, dict):
        return []
    receipts = []
    for key_name, item in items.items():
        if not isinstance(item, dict):
            continue
        phase = item.get('phase')
        fp = str(item.get('bundle_fingerprint') or '').strip()
        if phase != 'scored' and not (phase == 'deduped_existing' and fp):
            continue
        val = item.get('public_score')
        if type(val) not in (int, float) or not math.isfinite(val):
            continue
        sub_csv = str(item.get('submission_csv') or '').strip()
        bundle_dir = str(item.get('bundle_dir') or '').strip()
        item_is_kernels = bool(item.get('is_kernels_only', raw.get('is_kernels_only', False)))
        receipts.append({
            'key': str(item.get('key') or key_name),
            'task_id': str(item.get('task_id') or ''),
            'candidate': str(item.get('candidate') or ''),
            'candidate_record_id': str(item.get('candidate_record_id') or ''),
            'public_score': float(val),
            'is_kernels_only': item_is_kernels,
            'bundle_fingerprint': fp,
            'submission_csv': sub_csv,
            'bundle_dir': bundle_dir,
            'scored_file': (
                (Path(bundle_dir).name if bundle_dir else (Path(sub_csv).name if sub_csv else None))
                if item_is_kernels
                else (Path(sub_csv).name if sub_csv else (Path(bundle_dir).name if bundle_dir else None))
            ),
        })
    cache[key] = receipts
    return receipts


def _t0_public_score(controller, scores=None, ledger_receipts=None):
    receipts = controller._mid_ledger_receipts() if ledger_receipts is None else ledger_receipts
    t0_receipts = [
        r for r in receipts
        if r.get('task_id') == 't0-baseline' or r.get('key') == 't0-baseline::t0-baseline'
    ]
    if t0_receipts:
        mode = ((controller.config.get('selection') or {}).get('mode')
                or (controller.config.get('evaluation') or {}).get('mode')
                or controller.config['task']['metrics'].get('direction', 'max'))
        sign = 1.0 if mode == 'max' else -1.0
        best_t0 = max(
            t0_receipts,
            key=lambda r: (
                sign * float(r['public_score']),
                str(r.get('bundle_fingerprint') or ''),
                str(r.get('scored_file') or ''),
            ),
        )
        return best_t0['public_score'], best_t0.get('bundle_fingerprint') or None, best_t0.get('scored_file'), 'ledger_t0'
    score_map = controller._mid_public_score_map() if scores is None else scores
    val = score_map.get('t0-baseline::t0-baseline')
    if type(val) in (int, float) and math.isfinite(val):
        return float(val), None, None, 'state_t0'
    cfg_val = (controller.config.get('mid_submissions') or {}).get('t0_public_score')
    if type(cfg_val) in (int, float) and math.isfinite(cfg_val):
        return float(cfg_val), None, None, 'config_t0'
    return None, None, None, None


def _t0_dev_score(controller):
    for raw in (
        ((controller.config.get('task') or {}).get('metrics') or {}).get('threshold_reference'),
        (controller.config.get('selection') or {}).get('t0_dev_score'),
    ):
        if type(raw) in (int, float) and math.isfinite(raw):
            return float(raw)
    return None


def _competition_t0_record(controller, scores=None, ledger_receipts=None):
    if not controller._is_competition():
        return None
    for r in controller.state.get('candidates', []):
        if r.get('id') == 't0-baseline' or r.get('task_id') == 't0-baseline' or r.get('source') == 'host_qualified_startpoint':
            return None
    resolved = controller._resolve_startpoint_baseline_paths()
    if resolved is None:
        return None
    t0_lb, _, _, t0_src = controller._t0_public_score(scores=scores, ledger_receipts=ledger_receipts)
    t0_dev = _t0_dev_score(controller)
    deliv = resolved['delivery_path']
    dev_file = resolved['dev_file']
    metric = (
        (controller.config.get('selection') or {}).get('metric')
        or (controller.config.get('evaluation') or {}).get('metric')
        or ((controller.config.get('task') or {}).get('metrics') or {}).get('primary', 'dev_score')
    )
    ev_results = {metric: t0_dev, 'valid': True} if t0_dev is not None else {}
    parts = [resolved['delivery_file']]
    if t0_lb is not None:
        parts.append(f'verified LB={t0_lb:.6g}')
    if t0_dev is not None:
        parts.append(f'same-scale dev={t0_dev:.6g}')
    if t0_lb is None and t0_dev is None:
        parts.append('startpoint anchor')
    src_tag = t0_src or ('config_t0_dev' if t0_dev is not None else 'startpoint_anchor')
    return {
        'id': 't0-baseline',
        'task_id': 't0-baseline',
        'source': 'host_qualified_startpoint',
        'family': 'baseline',
        'deanchored': False,
        'inspiration_ids': [],
        'followups': [],
        'next_plan': None,
        'plan_status': 'not_applicable',
        'code_parent_candidate_id': None,
        'candidate_sha256': None,
        'return': {
            'status': 'completed',
            'task_id': 't0-baseline',
            'conclusion': f"Current T0 startpoint ({', '.join(parts)})",
            'candidate': {
                'path': str(dev_file),
                'delivery_path': str(deliv),
                'original_path': str(dev_file),
            },
            'delivery_validation': {
                'valid': True,
                'reason': f'Verified startpoint baseline ({src_tag}, {resolved["kind"]}:{resolved["delivery_file"]})',
            },
            'evaluation': {'config': {'metric': metric} if t0_dev is not None else {}, 'results': ev_results},
        },
    }


def _director_mid_variant_records(controller, existing_rows, receipts):
    """Synthesize standalone SHA256-verified candidate records for Director-queued MID variants.

    Never attaches an unbound different-SHA receipt onto an existing candidate record (which would
    cross-bind unrelated DEV/LB scores); instead, when Director explicitly staged a variant under
    `control/mid-director-requests/<cand>.json` and its on-disk artifact strictly matches the scored
    receipt's `bundle_fingerprint`, expose that variant as its own standalone candidate record.
    """
    req_dir = controller.root / 'control' / 'mid-director-requests'
    if not receipts or not req_dir.is_dir():
        return []
    sub_name = controller._submission_filename()
    is_kernels_cfg = controller._is_kernels_only_competition()
    known_ids = {str(r.get('id') or '') for r in existing_rows if isinstance(r, dict)}
    known_keys = set()
    known_shas = set()
    for r in existing_rows:
        if not isinstance(r, dict):
            continue
        rid = str(r.get('id') or '')
        tid = str(r.get('task_id') or '')
        if rid:
            known_keys.update({f'{tid}::{rid}', f"{tid}::{rid.replace(':', '-')}"})
        ret = r.get('return') or {}
        cand = ret.get('candidate') or {}
        dpath = cand.get('delivery_path') or cand.get('path')
        known_shas.update(_candidate_delivery_shas(controller, r, dpath, sub_name, is_kernels_cfg))

    variants = []
    for rec in receipts:
        if rec.get('task_id') == 't0-baseline':
            continue
        r_cid = str(rec.get('candidate_record_id') or '')
        r_key = str(rec.get('key') or '')
        if (r_cid and r_cid in known_ids) or (r_key and r_key in known_keys):
            continue
        fp_l = str(rec.get('bundle_fingerprint') or '').strip().lower()
        if not fp_l or fp_l in known_shas:
            continue
        cand_name = str(rec.get('candidate') or '').strip()
        tid = str(rec.get('task_id') or '').strip()
        if not cand_name or not tid:
            continue
        req_path = req_dir / f'{cand_name}.json'
        if not req_path.is_file():
            continue
        try:
            req_doc = read_json(req_path)
        except Exception:
            continue
        if not isinstance(req_doc, dict) or req_doc.get('task_id') != tid or req_doc.get('candidate') != cand_name:
            continue
        r_is_ko = bool(rec.get('is_kernels_only')) or is_kernels_cfg
        art_raw = rec.get('bundle_dir') if r_is_ko else rec.get('submission_csv')
        req_art_raw = req_doc.get('bundle_dir') if r_is_ko else req_doc.get('submission_csv')
        if not isinstance(art_raw, str) or not art_raw or not isinstance(req_art_raw, str) or not req_art_raw:
            continue
        try:
            art_p = Path(art_raw).resolve()
            req_art_p = Path(req_art_raw).resolve()
        except OSError:
            continue
        if art_p != req_art_p:
            continue
        if r_is_ko:
            if not art_p.is_dir():
                continue
            actual_sha = (controller._cached_delivery_artifact_info(
                str(art_p), sub_name, is_kernels_only=True,
            ) or {}).get('sha256')
        else:
            if not art_p.is_file():
                continue
            actual_sha = controller._cached_file_sha256(str(art_p))
        if not actual_sha or str(actual_sha).lower() != fp_l:
            continue
        if r_key in known_ids:
            continue
        known_ids.add(r_key)
        variants.append({
            'id': r_key,
            'task_id': tid,
            'source': 'director_mid_variant',
            'family': ((controller.state.get('tasks') or {}).get(tid) or {}).get('task', {}).get('line_id') or tid,
            'deanchored': False,
            'inspiration_ids': [],
            'followups': [],
            'next_plan': None,
            'plan_status': 'not_applicable',
            'code_parent_candidate_id': None,
            'candidate_sha256': fp_l[:16],
            'delivery_identity': {
                'is_kernels_only': r_is_ko,
                'file': art_p.name,
                'sha256': fp_l,
            },
            'return': {
                'status': 'completed',
                'task_id': tid,
                'conclusion': f'Director-queued MID variant ({cand_name}, LB={rec["public_score"]:.6g})',
                'candidate': {
                    'path': str(art_p),
                    'delivery_path': str(art_p),
                    'original_path': str(art_p),
                },
                'delivery_validation': {
                    'valid': True,
                    'reason': f'Verified Director MID variant ({art_p.name})',
                },
                'evaluation': {'config': {}, 'results': {}},
            },
        })
    return variants


def _all_candidate_records(controller, scores=None, ledger_receipts=None):
    rows = list(controller.state.get('candidates', []))
    receipts = controller._mid_ledger_receipts() if ledger_receipts is None else ledger_receipts
    t0_rec = controller._competition_t0_record(scores=scores, ledger_receipts=receipts)
    if t0_rec is not None:
        rows.append(t0_rec)
    rows.extend(_director_mid_variant_records(controller, rows, receipts))
    return rows


def _candidate_delivery_shas(controller, rec, deliv_path, sub_name, is_kernels_cfg):
    """Return lowercase SHA256 set for a candidate's own registered or Host-validated deliverable."""
    shas = set()
    deliv_exists = bool(deliv_path and Path(deliv_path).exists())
    # Only reuse persisted delivery_identity directly when the deliverable path is no longer on disk;
    # whenever the path exists on disk, always validate/recompute via _cached_delivery_artifact_info.
    if not deliv_exists and isinstance(rec, dict) and isinstance(rec.get('delivery_identity'), dict):
        saved_id = rec['delivery_identity']
        if bool(saved_id.get('is_kernels_only')) == is_kernels_cfg and saved_id.get('sha256'):
            shas.add(str(saved_id['sha256']).lower())
    dv_cand = None
    if isinstance(rec, dict):
        dv_obj = (rec.get('return') or {}).get('delivery_validation')
        if isinstance(dv_obj, dict) and dv_obj.get('valid') is True and isinstance(dv_obj.get('candidate'), str):
            dv_cand = dv_obj['candidate']
    for p_cand in (deliv_path, dv_cand):
        if not p_cand:
            continue
        deliv_info = controller._cached_delivery_artifact_info(
            p_cand, sub_name, rec=rec if p_cand == deliv_path else None, is_kernels_only=is_kernels_cfg,
        )
        if deliv_info.get('sha256'):
            shas.add(str(deliv_info['sha256']).lower())
        if not is_kernels_cfg and Path(p_cand).is_file():
            outer_sha = controller._cached_file_sha256(p_cand)
            if outer_sha:
                shas.add(str(outer_sha).lower())
    return shas


def _unique_fingerprint_owners(controller, receipts, sub_name, is_kernels_cfg):
    """Map each unmatched non-T0 `bundle_fingerprint` -> unique owning candidate record id.

    Prefers a candidate from the same `task_id`, then delivery-valid candidates, then earliest record.
    Guarantees a fingerprinted MID receipt never binds simultaneously to two different records.
    """
    unmatched_fps = {}
    for r in receipts:
        fp = str(r.get('bundle_fingerprint') or '').strip().lower()
        if not fp or r.get('task_id') == 't0-baseline' or r.get('candidate_record_id'):
            continue
        unmatched_fps.setdefault(fp, str(r.get('task_id') or ''))
    if not unmatched_fps:
        return {}
    owners = {}
    candidates = controller.state.get('candidates', [])
    for fp, receipt_tid in unmatched_fps.items():
        matching = []
        for idx_c, c_rec in enumerate(candidates):
            if not isinstance(c_rec, dict):
                continue
            c_tid = str(c_rec.get('task_id') or '')
            c_id = str(c_rec.get('id') or c_tid)
            if c_id == 't0-baseline' or c_tid == 't0-baseline' or c_rec.get('source') == 'host_qualified_startpoint':
                continue
            ret_c = c_rec.get('return') or {}
            cand_c = ret_c.get('candidate') or {}
            dpath = cand_c.get('delivery_path') or cand_c.get('path')
            c_shas = _candidate_delivery_shas(controller, c_rec, dpath, sub_name, is_kernels_cfg)
            if fp in c_shas:
                dv_ok = ((ret_c.get('delivery_validation') or {}).get('valid') is True)
                matching.append((
                    0 if (receipt_tid and c_tid == receipt_tid) else 1,
                    0 if dv_ok else 1,
                    idx_c,
                    c_id,
                ))
        if matching:
            matching.sort()
            owners[fp] = matching[0][3]
    return owners


def _resolve_candidate_lb(controller, tid, rec_id, result, *, source=None, rec=None, scores=None, ledger_receipts=None, hash_unscored=False):
    sub_name = controller._submission_filename()
    is_kernels_cfg = controller._is_kernels_only_competition()
    cand = (result or {}).get('candidate') or {}
    deliv_path = cand.get('delivery_path') or cand.get('path')
    deliv_exists_on_disk = bool(deliv_path and Path(deliv_path).exists())
    default_file = Path(deliv_path).name if deliv_path else None
    default_sha = None
    if not deliv_exists_on_disk and isinstance(rec, dict) and isinstance(rec.get('delivery_identity'), dict):
        saved_id = rec['delivery_identity']
        if bool(saved_id.get('is_kernels_only')) == is_kernels_cfg:
            if saved_id.get('file'):
                default_file = saved_id['file']
            default_sha = saved_id.get('sha256')

    if tid == 't0-baseline' or rec_id == 't0-baseline' or source == 'host_qualified_startpoint':
        t0_lb, t0_fp, t0_file, t0_src = controller._t0_public_score(scores=scores, ledger_receipts=ledger_receipts)
        if t0_lb is not None:
            # Only hash baseline deliverable when small direct file (<= 16 MiB) or when verifying a ledger fingerprint.
            need_t0_hash = bool(t0_fp) or hash_unscored
            if not need_t0_hash and deliv_path and not is_kernels_cfg:
                try:
                    p_d = Path(deliv_path)
                    if p_d.is_file() and p_d.stat().st_size <= 16 * 1024 * 1024:
                        need_t0_hash = True
                except OSError:
                    pass
            if need_t0_hash and deliv_path:
                deliv_info = controller._cached_delivery_artifact_info(
                    deliv_path, sub_name, rec=rec, is_kernels_only=is_kernels_cfg,
                )
                default_file = deliv_info['file'] or default_file
                default_sha = deliv_info['sha256']
            scored_sha = t0_fp or default_sha
            # Only assert file_match when comparing against an actual ledger fingerprint.
            file_match = (t0_fp.lower() == default_sha.lower()) if (t0_fp and default_sha) else None
            deliv_exists = bool(deliv_path and Path(deliv_path).exists())
            if file_match is False:
                return {
                    'public_score': None,
                    'unretrievable_public_score': t0_lb,
                    'scored_file': t0_file or default_file,
                    'scored_sha256': scored_sha,
                    'scored_delivery_path': None,
                    'scored_zip_member': None,
                    'scored_file_available': False,
                    'default_delivery_file': default_file,
                    'default_delivery_sha256': default_sha,
                    'file_match': False,
                    'source': 'ledger_unretrievable',
                }
            return {
                'public_score': t0_lb,
                'unretrievable_public_score': None,
                'scored_file': t0_file or default_file,
                'scored_sha256': scored_sha,
                'scored_delivery_path': deliv_path if deliv_exists else None,
                'scored_zip_member': None,
                'scored_file_available': deliv_exists,
                'default_delivery_file': default_file,
                'default_delivery_sha256': default_sha,
                'file_match': file_match,
                'source': t0_src,
            }

    receipts = controller._mid_ledger_receipts() if ledger_receipts is None else ledger_receipts
    matched_receipts = []
    if receipts:
        exact_keys = set()
        if rec_id:
            exact_keys.update({str(rec_id), f'{tid}::{rec_id}', f"{tid}::{str(rec_id).replace(':', '-')}"})
        seen_idx = set()
        cand_shas = set()
        if deliv_exists_on_disk:
            deliv_info = controller._cached_delivery_artifact_info(
                deliv_path, sub_name, rec=rec, is_kernels_only=is_kernels_cfg,
            )
            if deliv_info.get('file'):
                default_file = deliv_info['file']
            if deliv_info.get('sha256'):
                default_sha = deliv_info['sha256']
        if default_sha or deliv_path:
            cand_shas = _candidate_delivery_shas(controller, rec, deliv_path, sub_name, is_kernels_cfg)
        # (a) Exact explicit `candidate_record_id` match.
        for idx_r, r in enumerate(receipts):
            if rec_id and r.get('candidate_record_id') == rec_id:
                seen_idx.add(idx_r)
                matched_receipts.append(r)
        # (a') Exact versioned key match without explicit `candidate_record_id`:
        # Even when key/alias matches, strictly require a non-empty `bundle_fingerprint` matching
        # this candidate's actual deliverable SHA256 (never cross-bind different-SHA or unhashed aliases).
        if exact_keys:
            for idx_r, r in enumerate(receipts):
                if idx_r in seen_idx or r.get('key') not in exact_keys:
                    continue
                r_cid = r.get('candidate_record_id')
                if r_cid:
                    if rec_id and r_cid != rec_id:
                        continue
                    seen_idx.add(idx_r)
                    matched_receipts.append(r)
                    continue
                fp_l = str(r.get('bundle_fingerprint') or '').strip().lower()
                if not fp_l or not cand_shas or fp_l not in cand_shas:
                    continue
                seen_idx.add(idx_r)
                matched_receipts.append(r)

        # (b) Exact SHA256 `bundle_fingerprint` match against this record's own registered/Host-validated deliverable,
        # uniquely owned by one candidate record (`_unique_fingerprint_owners`).
        fp_candidates = [
            (idx_r, r) for idx_r, r in enumerate(receipts)
            if idx_r not in seen_idx
            and r.get('bundle_fingerprint')
            and r.get('task_id') != 't0-baseline'
            and not r.get('candidate_record_id')
        ]
        if fp_candidates and cand_shas:
            fp_owners = _unique_fingerprint_owners(controller, receipts, sub_name, is_kernels_cfg)
            eff_rec_id = str(rec_id or tid)
            for idx_r, r in fp_candidates:
                fp_l = str(r.get('bundle_fingerprint') or '').strip().lower()
                if fp_l in cand_shas and fp_owners.get(fp_l, eff_rec_id) == eff_rec_id:
                    seen_idx.add(idx_r)
                    matched_receipts.append(r)

    if matched_receipts:
        mode = ((controller.config.get('selection') or {}).get('mode')
                or (controller.config.get('evaluation') or {}).get('mode')
                or controller.config['task']['metrics'].get('direction', 'max'))
        sign = 1.0 if mode == 'max' else -1.0
        evaluated = []
        for matched in matched_receipts:
            receipt_is_kernels = bool(matched.get('is_kernels_only')) or is_kernels_cfg
            r_default_file = default_file
            r_default_sha = default_sha
            if deliv_path:
                deliv_info = controller._cached_delivery_artifact_info(
                    deliv_path, sub_name, rec=rec, is_kernels_only=receipt_is_kernels,
                )
                r_default_file = deliv_info['file'] or r_default_file
                r_default_sha = deliv_info['sha256']
            fp = matched.get('bundle_fingerprint') or None
            sub_csv = matched.get('submission_csv') or None
            bundle_dir = matched.get('bundle_dir') or None
            scored_file = matched.get('scored_file') or r_default_file
            # A fingerprinted receipt needs a verified delivery, even when the archive is gone.
            file_match = fp.lower() == (r_default_sha or '').lower() if fp else None
            scored_delivery_path = None
            scored_zip_member = None
            if file_match is False:
                if receipt_is_kernels:
                    if bundle_dir and Path(bundle_dir).is_dir():
                        b_info = controller._cached_delivery_artifact_info(
                            bundle_dir, sub_name, is_kernels_only=True,
                        )
                        b_sha = b_info.get('sha256')
                        if not fp or (b_sha and b_sha.lower() == fp.lower()):
                            scored_delivery_path = bundle_dir
                else:
                    if sub_csv and Path(sub_csv).is_file():
                        csv_sha = controller._cached_file_sha256(sub_csv)
                        if not fp or (csv_sha and csv_sha.lower() == fp.lower()):
                            scored_delivery_path = sub_csv
                    if deliv_path and fp:
                        scored_zip_member = controller._cached_zip_find_member_by_sha256(deliv_path, fp)
                scored_file_available = bool(scored_delivery_path or scored_zip_member)
                if not scored_file_available:
                    evaluated.append({
                        'public_score': None,
                        'unretrievable_public_score': matched['public_score'],
                        'scored_file': scored_file,
                        'scored_sha256': fp or r_default_sha,
                        'scored_delivery_path': None,
                        'scored_zip_member': None,
                        'scored_file_available': False,
                        'default_delivery_file': r_default_file,
                        'default_delivery_sha256': r_default_sha,
                        'file_match': False,
                        'source': 'ledger_unretrievable',
                    })
                    continue
            else:
                scored_delivery_path = deliv_path if (deliv_path and Path(deliv_path).exists()) else None
                scored_file_available = bool(scored_delivery_path)
            evaluated.append({
                'public_score': matched['public_score'],
                'unretrievable_public_score': None,
                'scored_file': scored_file,
                'scored_sha256': fp or r_default_sha,
                'scored_delivery_path': scored_delivery_path,
                'scored_zip_member': scored_zip_member,
                'scored_file_available': scored_file_available,
                'default_delivery_file': r_default_file,
                'default_delivery_sha256': r_default_sha,
                'file_match': file_match,
                'source': 'ledger_file_mismatch' if file_match is False else 'ledger_exact',
            })

        retrievable = [ev for ev in evaluated if ev['public_score'] is not None and ev['scored_file_available'] is not False]
        if retrievable:
            return max(
                retrievable,
                key=lambda ev: (
                    sign * float(ev['public_score']),
                    1 if ev['file_match'] is True else 0,
                    str(ev.get('scored_sha256') or ''),
                    str(ev.get('scored_file') or ''),
                ),
            )
        return max(
            evaluated,
            key=lambda ev: (
                sign * float(ev['unretrievable_public_score']) if ev.get('unretrievable_public_score') is not None else -math.inf,
                str(ev.get('scored_sha256') or ''),
                str(ev.get('scored_file') or ''),
            ),
        )

    # Never fall back to unbound `tid::alias` score-map keys in official ranking, even when
    # MID_LEDGER / MID_FEEDBACK files are absent. Without a verified ledger receipt (explicit
    # `candidate_record_id` or matching delivery SHA256), only an explicit `rec::<id>` binding
    # may supply a score-map value, and never when MID_LEDGER already has unmatched receipts
    # for this task.
    has_unmatched_task_receipt = any(
        r.get('task_id') == tid
        for r in (receipts or [])
    )
    if has_unmatched_task_receipt:
        pub_val = None
    else:
        score_map = controller._mid_public_score_map() if scores is None else scores
        raw_rec_val = score_map.get(f'rec::{rec_id}') if (rec_id and score_map) else None
        pub_val = float(raw_rec_val) if (type(raw_rec_val) in (int, float) and math.isfinite(raw_rec_val)) else None
    if pub_val is not None:
        return {
            'public_score': pub_val,
            'unretrievable_public_score': None,
            'scored_file': default_file,
            'scored_sha256': default_sha,
            'scored_delivery_path': deliv_path,
            'scored_zip_member': None,
            'scored_file_available': bool(deliv_path and Path(deliv_path).exists()),
            'default_delivery_file': default_file,
            'default_delivery_sha256': default_sha,
            'file_match': None,
            'source': 'state_score_map',
        }
    # Unscored candidate: do NOT read/hash multi-GB delivery archives on heartbeats or board refreshes!
    if hash_unscored and deliv_path:
        deliv_info = controller._cached_delivery_artifact_info(
            deliv_path, sub_name, rec=rec, is_kernels_only=is_kernels_cfg,
        )
        default_file = deliv_info['file'] or default_file
        default_sha = deliv_info['sha256']
    return {
        'public_score': None,
        'unretrievable_public_score': None,
        'scored_file': None,
        'scored_sha256': None,
        'scored_delivery_path': None,
        'scored_zip_member': None,
        'scored_file_available': None,
        'default_delivery_file': default_file,
        'default_delivery_sha256': default_sha,
        'file_match': None,
        'source': None,
    }


def _marginal_gain(controller, result, key):
    if not key or not isinstance(result, dict):
        return None
    for src in (
        result.get('host_feedback'),
        (result.get('evaluation') or {}).get('results'),
        result,
    ):
        if isinstance(src, dict):
            val = src.get(key)
            if type(val) in (int, float) and math.isfinite(val):
                return float(val)
    return None


_CONTRADICT_VERDICTS = frozenset({
    'reject', 'rejected', 'contradict', 'contradicted', 'regressed',
    'fail', 'failed', 'hold_t0', 'fallback_t0',
})

_STRONG_CONTRADICT_REASONS = (
    'bijection_inflation_collapse',
    'bijection_overdispersion',
    'internet_enabled_in_metadata',
)


def _load_confirm_ledger_index(controller):
    """Load optional isolated confirm ledger receipts (*confirm_ledger*.json) under controller.root."""
    by_bundle, by_entry, by_cand = {}, {}, {}
    root = getattr(controller, 'root', None)
    if not root:
        return by_bundle, by_entry, by_cand
    try:
        root_p = Path(root)
        candidates = []
        if root_p.is_dir():
            candidates.extend(sorted(root_p.glob('*confirm_ledger*.json')))
            ctrl_dir = root_p / 'control'
            if ctrl_dir.is_dir():
                candidates.extend(sorted(ctrl_dir.glob('*confirm_ledger*.json')))
    except OSError:
        return by_bundle, by_entry, by_cand
    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError):
            continue
        entries = doc.get('entries') if isinstance(doc, dict) else None
        if not isinstance(entries, list):
            continue
        for ent in entries:
            if not isinstance(ent, dict):
                continue
            bsha = str(ent.get('bundle_sha256') or '').strip().lower()
            esha = str(ent.get('entry_sha256') or '').strip().lower()
            cid = str(ent.get('candidate_id') or '').strip()
            if bsha:
                by_bundle[bsha] = ent
            if esha:
                by_entry[esha] = ent
            if cid:
                by_cand[cid] = ent
    return by_bundle, by_entry, by_cand


def _match_confirm_entry(row, ledger_index):
    by_bundle, by_entry, by_cand = ledger_index
    if not (by_bundle or by_entry or by_cand):
        return None
    ret = row.get('return') if isinstance(row.get('return'), dict) else {}
    ev_res = ((ret.get('evaluation') or {}).get('results'))
    ev_res = ev_res if isinstance(ev_res, dict) else {}
    bsha = str(ev_res.get('candidate_bundle_sha256') or '').strip().lower()
    if bsha and bsha in by_bundle:
        return by_bundle[bsha]
    esha = str(ev_res.get('candidate_entry_sha256') or '').strip().lower()
    if esha and esha in by_entry:
        return by_entry[esha]
    for key in (row.get('id'), row.get('task_id')):
        ks = str(key or '').strip()
        if ks and ks in by_cand:
            return by_cand[ks]
    return None


def _local_ruler_contradicts_dev(row, *, mode='max', t0_row=None, confirm_entry=None):
    """Detect explicit contradiction between primary dev and secondary local confirmation/replay ruler."""
    ret = row.get('return') if isinstance(row.get('return'), dict) else {}
    ev_res = ((ret.get('evaluation') or {}).get('results'))
    ev_res = ev_res if isinstance(ev_res, dict) else {}
    sign = 1.0 if mode == 'max' else -1.0
    containers = [ev_res, ret]
    for sub_k in ('confirmation', 'confirm_result', 'replay_check', 'replay_evaluation'):
        for parent in (ev_res, ret):
            sub = parent.get(sub_k)
            if isinstance(sub, dict):
                containers.append(sub)
    for box in containers:
        if box.get('ruler_contradiction') is True or box.get('local_ruler_conflict') is True:
            return True, 'explicit_ruler_contradiction_flag'
        for vk in ('confirm_verdict', 'replay_verdict', 'verdict'):
            raw_v = box.get(vk)
            if isinstance(raw_v, str) and raw_v.strip().lower() in _CONTRADICT_VERDICTS:
                return True, f'{vk}={raw_v.strip().lower()}'
        for dk in ('confirm_delta_vs_t0', 'replay_delta_vs_t0', 'confirmation_delta', 'replay_delta'):
            dv = box.get(dk)
            if type(dv) in (int, float) and math.isfinite(dv) and (sign * float(dv)) < -1e-12:
                return True, f'{dk}={float(dv):.6g}'
    # Multi-sample replay scorer (`samples` / `valid`) explicit failure evidence
    if ev_res.get('valid') is False:
        return True, 'replay_invalid'
    samples = ev_res.get('samples')
    if isinstance(samples, list) and samples:
        for s in samples:
            if not isinstance(s, dict):
                continue
            if s.get('valid') is False:
                return True, f"replay_sample_invalid(salt={s.get('salt')})"
            for sub_k, sub_v in s.items():
                if isinstance(sub_v, dict) and str(sub_v.get('status') or '').upper() in ('FAIL', 'ERROR'):
                    return True, f"replay_track_failed({sub_k}:{sub_v.get('status')})"
    # Advisory confirmation scorer (`advisory_reasons` / `regimes` / `deltas_vs_anchor`):
    # NEVER blanket-reject generic advisory WARN; trigger only on explicit structural/directional contradiction.
    adv_reasons = ev_res.get('advisory_reasons')
    if isinstance(adv_reasons, list):
        for rsn in adv_reasons:
            rsn_s = str(rsn or '').strip().lower()
            if any(tok in rsn_s for tok in _STRONG_CONTRADICT_REASONS):
                return True, f'structural_contradiction({rsn_s[:48]})'
    regimes = ev_res.get('regimes') if isinstance(ev_res.get('regimes'), dict) else {}
    ex_infl = regimes.get('excess_bijection_inflation')
    fms_gap = regimes.get('full_minus_sparse_gap')
    if type(ex_infl) in (int, float) and math.isfinite(ex_infl) and float(ex_infl) > 0.020:
        return True, f'excess_bijection_inflation({float(ex_infl):+.4f})'
    if type(fms_gap) in (int, float) and math.isfinite(fms_gap) and float(fms_gap) > 0.025:
        return True, f'full_minus_sparse_gap({float(fms_gap):+.4f})'
    deltas = ev_res.get('deltas_vs_anchor') if isinstance(ev_res.get('deltas_vs_anchor'), dict) else {}
    d_sp = deltas.get('sparse_k1_4')
    d_mx = deltas.get('mixed_753053')
    d_k1 = deltas.get('singleton_k1')
    if (
        type(d_sp) in (int, float) and math.isfinite(d_sp) and float(d_sp) < -0.003
        and (
            (type(d_mx) in (int, float) and math.isfinite(d_mx) and float(d_mx) < -0.003)
            or (type(d_k1) in (int, float) and math.isfinite(d_k1) and float(d_k1) < -0.003)
        )
    ):
        return True, f'multi_regime_regression(sparse={float(d_sp):+.4f})'
    # Independent blind-holdout confirm ledger receipt (matched by bundle/entry sha256 or candidate_id)
    if isinstance(confirm_entry, dict):
        c_gap = confirm_entry.get('full_minus_sparse_gap')
        if type(c_gap) in (int, float) and math.isfinite(c_gap) and float(c_gap) > 0.025:
            return True, f'confirm_ledger_bijection_inflation({float(c_gap):+.4f})'
        c_dl = confirm_entry.get('deltas_vs_anchor') if isinstance(confirm_entry.get('deltas_vs_anchor'), dict) else {}
        c_sp = c_dl.get('sparse_k1_4')
        c_mx = c_dl.get('mixed_753053')
        t0_dev = (t0_row or {}).get('dev_score')
        c_dev = row.get('dev_score')
        dev_improves = (
            c_dev is not None and (t0_dev is None or (sign * (float(c_dev) - float(t0_dev))) > 1e-12)
        )
        if dev_improves and (
            (type(c_sp) in (int, float) and math.isfinite(c_sp) and float(c_sp) < -0.003)
            or (type(c_mx) in (int, float) and math.isfinite(c_mx) and float(c_mx) < -0.003)
        ):
            return True, f'confirm_ledger_regression(sparse={c_sp},mixed={c_mx})'
    # Compare candidate secondary confirm/replay score against T0 secondary score when both exist
    t0_ev = (((t0_row or {}).get('return') or {}).get('evaluation') or {}).get('results')
    t0_ev = t0_ev if isinstance(t0_ev, dict) else {}
    for sk, t0_k in (('confirm_score', 't0_confirm_score'), ('replay_score', 't0_replay_score')):
        c_val = ev_res.get(sk)
        if not (type(c_val) in (int, float) and math.isfinite(c_val)):
            continue
        b_val = ev_res.get(t0_k)
        if not (type(b_val) in (int, float) and math.isfinite(b_val)):
            b_val = t0_ev.get(sk)
        if type(b_val) in (int, float) and math.isfinite(b_val):
            t0_dev = (t0_row or {}).get('dev_score')
            c_dev = row.get('dev_score')
            dev_improves = (
                c_dev is not None and (t0_dev is None or (sign * (float(c_dev) - float(t0_dev))) > 1e-12)
            )
            if dev_improves and (sign * (float(c_val) - float(b_val))) < -1e-12:
                return True, f'{sk}_below_t0({float(c_val):.6g} vs {float(b_val):.6g})'
    return False, ''


def rank_candidates(controller, scores=None, ledger_receipts=None):
    """Unified read-safe ranking across baseline + candidates with cached file-exact LB binding."""
    scores = controller._mid_public_score_map() if (scores is None and controller._is_competition()) else (scores or {})
    receipts = controller._mid_ledger_receipts() if (ledger_receipts is None and controller._is_competition()) else (ledger_receipts or [])
    cand_rows = controller._all_candidate_records(scores=scores, ledger_receipts=receipts)
    if cand_rows:
        raw_rows = [(idx, row['task_id'], row['return'], row.get('id') or row['task_id'], row) for idx, row in enumerate(cand_rows)]
    else:
        raw_rows = [
            (idx, tid, e['return'], tid, None)
            for idx, (tid, e) in enumerate(controller.state.get('tasks', {}).items())
            if (e.get('return') or {}).get('status') in ('completed', 'refuted') and (e.get('return') or {}).get('candidate')
        ]
    rule = controller.config.get('selection') or {
        'metric': (controller.config.get('evaluation') or {}).get('metric', controller.config['task']['metrics'].get('primary', 'dev_score')),
        'mode': (controller.config.get('evaluation') or {}).get('mode', controller.config['task']['metrics'].get('direction', 'max')),
    }
    metric = rule['metric']
    mode = rule['mode']
    mg_key = rule.get('marginal_gain_key') if isinstance(rule, dict) else None
    need_delivery = bool(controller.config.get('delivery_validation'))
    scored = []
    by_id = {}
    for idx, tid, result, rec_id, rec in raw_rows:
        ev_res = (result.get('evaluation') or {}).get('results')
        dev_val = None
        if isinstance(ev_res, dict):
            raw_dev = ev_res.get(metric)
            if type(raw_dev) in (int, float) and math.isfinite(raw_dev) and ev_res.get('valid') is not False:
                dev_val = float(raw_dev)
        mg_val = controller._marginal_gain(result, mg_key) if mg_key else None
        if controller._is_competition():
            lb = controller._resolve_candidate_lb(
                tid, rec_id, result,
                source=(rec or {}).get('source'),
                rec=rec,
                scores=scores, ledger_receipts=receipts,
            )
        else:
            lb = {
                'public_score': None, 'unretrievable_public_score': None,
                'scored_file': None, 'scored_sha256': None,
                'scored_delivery_path': None, 'scored_zip_member': None,
                'scored_file_available': None,
                'default_delivery_file': None, 'default_delivery_sha256': None,
                'file_match': None, 'source': None,
            }
        row_item = {
            'idx': idx,
            'id': rec_id,
            'task_id': tid,
            'return': result,
            'record': rec,
            'source': (rec or {}).get('source'),
            'dev_score': dev_val,
            'marginal_gain': mg_val,
            'public_score': lb['public_score'],
            'unretrievable_public_score': lb.get('unretrievable_public_score'),
            'scored_file': lb['scored_file'],
            'scored_sha256': lb['scored_sha256'],
            'scored_delivery_path': lb['scored_delivery_path'],
            'scored_zip_member': lb['scored_zip_member'],
            'scored_file_available': lb.get('scored_file_available'),
            'default_delivery_file': lb['default_delivery_file'],
            'default_delivery_sha256': lb['default_delivery_sha256'],
            'file_match': lb['file_match'],
            'lb_source': lb['source'],
            'delivery_valid': (not need_delivery) or ((result.get('delivery_validation') or {}).get('valid') is True),
        }
        scored.append(row_item)
        by_id[rec_id] = row_item

    incomplete = [
        {'task_id': r['task_id'], 'id': r['id'], 'reason': (r['return'].get('delivery_validation') or {}).get('reason', 'incomplete delivery')}
        for r in scored if not r['delivery_valid']
    ]
    unscored = [r['task_id'] for r in scored if r['public_score'] is None and r['dev_score'] is None]
    lb_tie_break = {'enabled': False, 'applied': False, 'epsilon': 0.0, 'protocol_validity': None, 'band_ids': []}
    conservative_t0_fallback = {'applied': False, 'reason': None, 'contradicted_ids': []}
    if controller.config.get('evaluation') or controller.config.get('selection') or controller.config['condition'] == 'I':
        eligible = [r for r in scored if r['delivery_valid'] and (r['public_score'] is not None or r['dev_score'] is not None)]
        if controller._is_competition():
            eligible.sort(key=lambda r: (
                0 if r['public_score'] is not None else 1,
                ((-r['public_score'] if mode == 'max' else r['public_score']) if r['public_score'] is not None else float('inf')),
                (-(r['marginal_gain'] if r['marginal_gain'] is not None else 0.0) if mg_key else 0.0),
                ((-r['dev_score'] if mode == 'max' else r['dev_score']) if r['dev_score'] is not None else float('inf')),
                0 if r['id'] == 't0-baseline' else 1,
                r['idx'],
                r['task_id'],
            ))
            # Conservative fallback / contradiction demotion when NO verified Public LB exists AND
            # local confirmation/replay rulers explicitly contradict challenger(s):
            # prefer uncontradicted challenger beating T0; fall back to T0 when none exists.
            has_any_lb = any(r['public_score'] is not None for r in eligible)
            t0_row = next(
                (r for r in scored if (r['id'] == 't0-baseline' or r['task_id'] == 't0-baseline' or r.get('source') == 'host_qualified_startpoint') and r['delivery_valid']),
                None,
            )
            for r in scored:
                r['local_ruler_contradicted'] = False
                r['local_ruler_contradiction_reason'] = ''
            if not has_any_lb and t0_row is not None and eligible:
                confirm_idx = _load_confirm_ledger_index(controller)
                contradicted = []
                uncontradicted_beats_t0 = []
                uncontradicted_other = []
                contradicted_rows = []
                sign = 1.0 if mode == 'max' else -1.0
                for r in eligible:
                    if r['id'] == t0_row['id']:
                        continue
                    c_entry = _match_confirm_entry(r, confirm_idx)
                    is_bad, bad_reason = _local_ruler_contradicts_dev(r, mode=mode, t0_row=t0_row, confirm_entry=c_entry)
                    if is_bad:
                        r['local_ruler_contradicted'] = True
                        r['local_ruler_contradiction_reason'] = bad_reason
                        contradicted.append((r['id'], bad_reason))
                        contradicted_rows.append(r)
                    else:
                        if t0_row['dev_score'] is None or (r['dev_score'] is not None and sign * (float(r['dev_score']) - float(t0_row['dev_score'])) > 1e-12):
                            uncontradicted_beats_t0.append(r)
                        else:
                            uncontradicted_other.append(r)
                if contradicted:
                    eligible = [*uncontradicted_beats_t0, t0_row, *uncontradicted_other, *contradicted_rows]
                    if not uncontradicted_beats_t0:
                        conservative_t0_fallback = {
                            'applied': True,
                            'reason': '; '.join(f'{cid}:{rsn}' for cid, rsn in contradicted[:4]),
                            'contradicted_ids': [cid for cid, _ in contradicted],
                        }
                    else:
                        conservative_t0_fallback = {
                            'applied': False,
                            'reason': None,
                            'contradicted_ids': [cid for cid, _ in contradicted],
                        }
            # Guarded LB noise-band tie-break: ONLY when explicitly configured (lb_tie_epsilon > 0)
            # AND file-exact CV/LB protocol_validity is proven 'predictive' (never overrides unaligned CV!).
            lb_tie_eps = float((controller.config.get('selection') or {}).get('lb_tie_epsilon', 0.0) or 0.0)
            if lb_tie_eps > 0.0 and eligible and eligible[0]['public_score'] is not None:
                from rsi_agent.plugins.hard_gates import compute_protocol_validity
                pts = [
                    (r['id'], float(r['dev_score']), float(r['public_score']))
                    for r in scored
                    if r['file_match'] is not False and r['dev_score'] is not None and r['public_score'] is not None
                ]
                pv = compute_protocol_validity(pts, mode=mode)
                lb_tie_break.update(enabled=True, epsilon=lb_tie_eps, protocol_validity=pv['status'])
                if pv['status'] == 'predictive':
                    top_lb = float(eligible[0]['public_score'])
                    sign = 1.0 if mode == 'max' else -1.0
                    in_band = [
                        r for r in eligible
                        if r['public_score'] is not None
                        and r['file_match'] is not False
                        and r['dev_score'] is not None
                        and (sign * (top_lb - float(r['public_score']))) <= lb_tie_eps + 1e-12
                    ]
                    if len(in_band) >= 2:
                        band_ids = {r['id'] for r in in_band}
                        in_band.sort(key=lambda r: (
                            -r['dev_score'] if mode == 'max' else r['dev_score'],
                            -r['public_score'] if mode == 'max' else r['public_score'],
                            0 if r['id'] == 't0-baseline' else 1,
                            r['idx'],
                        ))
                        rest = [r for r in eligible if r['id'] not in band_ids]
                        eligible = in_band + rest
                        lb_tie_break.update(applied=True, band_ids=[r['id'] for r in in_band])
        else:
            eligible.sort(key=lambda r: (
                (-r['dev_score'] if mode == 'max' else r['dev_score']),
                r['task_id'],
            ))
    else:
        eligible = [r for r in scored if r['delivery_valid']]
    return {
        'metric': metric,
        'mode': mode,
        'eligible': eligible,
        'scored': scored,
        'by_id': by_id,
        'incomplete': incomplete,
        'unscored': unscored,
        'lb_tie_break': lb_tie_break,
        'conservative_t0_fallback': conservative_t0_fallback,
    }


def _resolve_final_delivery_for_selection(controller, tid, rec_id, source, result, candidate, path):
    """Unified file-exact delivery resolution shared by explicit finish, promote_saved_selection, and choose_best."""
    default_deliv = (
        (candidate.get('delivery_path') or path)
        if (controller.config.get('delivery_validation') or controller._is_competition())
        else path
    )
    if not controller._is_competition():
        return default_deliv, None, None
    lb = controller._resolve_candidate_lb(tid, rec_id, result, source=source)
    has_lb_claim = (lb.get('public_score') is not None) or (lb.get('unretrievable_public_score') is not None)
    scored_sha = (lb.get('scored_sha256') or '').lower()
    is_ledger_lb = lb.get('source') in ('ledger_exact', 'ledger_file_mismatch', 'ledger_unretrievable', 'ledger_t0')
    file_match = lb.get('file_match')
    # Re-verify mutable Type C directory bytes directly at final-lock time to prevent same-tick in-place mutation.
    if (has_lb_claim and is_ledger_lb and scored_sha and file_match is not False
            and controller._is_kernels_only_competition() and default_deliv and Path(default_deliv).is_dir()):
        live_sha = (_bundle_dir_sha256(default_deliv) or '').lower()
        if live_sha != scored_sha:
            file_match = False
            lb = dict(lb, file_match=False, scored_delivery_path=None, scored_file_available=False)
    if has_lb_claim and file_match is False:
        scored_p = lb.get('scored_delivery_path')
        if scored_p:
            sp = Path(scored_p)
            if sp.is_file():
                if controller._is_kernels_only_competition() and sp.suffix.lower() == '.zip':
                    actual_sha = (_bundle_zip_sha256(scored_p) or '').lower()
                else:
                    actual_sha = (controller._cached_file_sha256(scored_p) or '').lower()
                if not scored_sha or actual_sha == scored_sha:
                    return scored_p, None, lb
            elif sp.is_dir() and controller._is_kernels_only_competition():
                actual_sha = (_bundle_dir_sha256(scored_p) or '').lower()
                if not scored_sha or actual_sha == scored_sha:
                    return scored_p, None, lb
        zip_member = lb.get('scored_zip_member')
        if zip_member and default_deliv and Path(default_deliv).is_file() and Path(default_deliv).suffix.lower() == '.zip':
            return default_deliv, zip_member, lb
        raise ValueError(
            f"Verified scored delivery file for {rec_id or tid} "
            f"({lb.get('scored_file') or 'unknown'} sha256={scored_sha[:12] or 'unknown'}) "
            f"is unavailable; refusing to lock mismatched default delivery ({lb.get('default_delivery_file')})"
        )
    if (not controller._is_kernels_only_competition()
            and default_deliv and Path(default_deliv).is_file()
            and Path(default_deliv).suffix.lower() == '.zip'
            and scored_sha):
        outer_sha = (controller._cached_file_sha256(default_deliv) or '').lower()
        if outer_sha != scored_sha:
            matched_member = controller._cached_zip_find_member_by_sha256(default_deliv, scored_sha)
            if matched_member:
                return default_deliv, matched_member, lb
    return default_deliv, None, lb


def candidate_outranks(challenger, incumbent, *, mode='max', is_competition=False, mg_key=None, lb_tie_break=None):
    """Return True iff `challenger` strictly outranks `incumbent` under the unified ranking rule."""
    if challenger is None:
        return False
    if incumbent is None:
        return True
    if challenger.get('id') == incumbent.get('id') and challenger.get('task_id') == incumbent.get('task_id'):
        return False
    sign = 1.0 if mode == 'max' else -1.0
    if is_competition:
        c_pub = challenger.get('public_score')
        i_pub = incumbent.get('public_score')
        if c_pub is not None and i_pub is None:
            return True
        if c_pub is None and i_pub is not None:
            return False
        if c_pub is not None and i_pub is not None:
            tb = lb_tie_break if isinstance(lb_tie_break, dict) else {}
            if tb.get('applied') and challenger.get('id') in (tb.get('band_ids') or []) and incumbent.get('id') in (tb.get('band_ids') or []):
                band = tb.get('band_ids') or []
                return band.index(challenger.get('id')) < band.index(incumbent.get('id'))
            diff_pub = sign * (float(c_pub) - float(i_pub))
            if abs(diff_pub) > 1e-12:
                return diff_pub > 0
        if c_pub is None and i_pub is None:
            c_bad = bool(challenger.get('local_ruler_contradicted'))
            i_bad = bool(incumbent.get('local_ruler_contradicted'))
            if i_bad and not c_bad:
                return True
            if c_bad and not i_bad:
                return False
    if mg_key:
        c_mg = challenger.get('marginal_gain')
        i_mg = incumbent.get('marginal_gain')
        if c_mg is not None and i_mg is not None and abs(float(c_mg) - float(i_mg)) > 1e-12:
            return float(c_mg) > float(i_mg)
    c_dev = challenger.get('dev_score')
    i_dev = incumbent.get('dev_score')
    if c_dev is not None and i_dev is None:
        return True
    if c_dev is None and i_dev is not None:
        return False
    if c_dev is not None and i_dev is not None:
        diff_dev = sign * (float(c_dev) - float(i_dev))
        if abs(diff_dev) > 1e-12:
            return diff_dev > 0
    return False


def primary_score(config, result):
    ev = (result or {}).get('evaluation') or {}
    res = ev.get('results') or {}
    cfg = ev.get('config') or {}
    metric = cfg.get('metric') or (config.get('evaluation') or {}).get('metric') or (config.get('selection') or {}).get('metric')
    mode = cfg.get('mode') or (config.get('evaluation') or {}).get('mode') or (config.get('selection') or {}).get('mode') or config['task']['metrics'].get('direction', 'max')
    val = res.get(metric) if (metric and isinstance(res, dict)) else None
    if res.get('valid') is False or type(val) not in (int, float) or not math.isfinite(val):
        return None, mode
    return float(val), mode


def selection_audit(ranking):
    eligible = ranking['eligible']
    return {
        'metric': ranking['metric'],
        'eligible': [row['task_id'] for row in eligible],
        'lb_tie_break': ranking.get('lb_tie_break'),
        'conservative_t0_fallback': ranking.get('conservative_t0_fallback'),
        'eligible_ids': [row['id'] for row in eligible],
        'dual_ruler_public_scores': {row['task_id']: row['public_score'] for row in eligible if row['public_score'] is not None},
        'ranked_deliverables': [
            {
                'id': row['id'],
                'task_id': row['task_id'],
                'public_score': row['public_score'],
                'dev_score': row['dev_score'],
                'scored_file': row['scored_file'],
                'scored_sha256': row['scored_sha256'][:16] if row['scored_sha256'] else None,
                'default_delivery_file': row['default_delivery_file'],
                'default_delivery_sha256': row['default_delivery_sha256'][:16] if row['default_delivery_sha256'] else None,
                'file_match': row['file_match'],
                'lb_source': row['lb_source'],
            }
            for row in eligible[:10]
        ],
        'incomplete_deliveries': ranking['incomplete'],
        'unscored': ranking['unscored'],
    }
