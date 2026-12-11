"""Evaluate immutable candidates with the task's explicit scorer and reuse receipts."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import tempfile
import time
import zipfile

from rsi_ml.native_execution import read, save, terminate_tree


class StrategyCoverageError(ValueError):
    reason_code = 'DELIVERY_STRATEGY_COVERAGE'


def validate_strategy_coverage(result, policy):
    """Check counts computed by the task's Host scorer, not researcher pass flags.

    Eligibility is decided before a model response is available. A successful
    strategy can leave a prediction unchanged; changed rows are not coverage.
    """
    minimum = policy.get('minimum_usable_fraction') if isinstance(policy, dict) else None
    if type(minimum) not in (int, float) or not math.isfinite(minimum) or not 0 < minimum <= 1:
        raise StrategyCoverageError('Declare a strategy minimum_usable_fraction in (0, 1]')
    strategies = result.get('strategy_coverage')
    if not isinstance(strategies, list) or not strategies:
        raise StrategyCoverageError('Host scorer must report strategy_coverage counts for the candidate')
    declared = result.get('declared_strategies')
    if (not isinstance(declared,list) or not declared or
            any(not isinstance(v,str) or not v for v in declared) or len(set(declared))!=len(declared)):
        raise StrategyCoverageError('Host scorer must enumerate the strategies declared by the candidate recipe')
    checked = []
    seen = set()
    for strategy in strategies:
        ident = strategy.get('id') if isinstance(strategy, dict) else None
        if not isinstance(ident, str) or not ident or ident in seen:
            raise StrategyCoverageError('Coverage needs unique nonempty strategy IDs')
        seen.add(ident)
        splits = {}
        for split in ('development', 'test'):
            counts = strategy.get(split)
            if not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0
                    for k in ('eligible', 'attempted', 'parsed', 'usable')):
                raise StrategyCoverageError('Missing nonnegative Host counts for '+ident+':'+split)
            eligible, attempted, parsed, usable = (counts[k] for k in ('eligible', 'attempted', 'parsed', 'usable'))
            if not usable <= parsed <= attempted <= eligible:
                raise StrategyCoverageError('Inconsistent strategy counts for '+ident+':'+split)
            fallback = eligible - usable
            if 'fallback' in counts and counts['fallback'] != fallback:
                raise StrategyCoverageError('Fallback count differs for '+ident+':'+split)
            fraction = usable / eligible if eligible else None
            splits[split] = {**counts, 'fallback':fallback, 'usable_fraction':fraction,
                             'parse_fraction':parsed/attempted if attempted else None}
            if eligible and usable < minimum * eligible:
                raise StrategyCoverageError('Strategy coverage below declared minimum: '+ident+':'+split+
                    ' usable '+str(usable)+'/'+str(eligible)+'; minimum '+str(minimum))
        checked.append({'id':ident, **splits})
    if seen != set(declared):
        raise StrategyCoverageError('Coverage must include every declared strategy, including routes with no cache or output')
    return {'valid':True, 'minimum_usable_fraction':minimum, 'strategies':checked,
            'scope':'Task Host scorer counts; unchanged predictions can be successfully processed. No performance claim.'}


def same_file(left, right):
    left, right = Path(left), Path(right)
    try:
        if os.path.samefile(left, right):
            return True
    except OSError:
        return False
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open('rb') as a, right.open('rb') as b:
        while True:
            block = a.read(1024 * 1024)
            if block != b.read(1024 * 1024):
                return False
            if not block:
                return True


def _freeze_snapshot(source, snapshot, *, reusable_immutable=False):
    snapshot.parent.mkdir(exist_ok=True)
    if snapshot.exists():
        if not same_file(source, snapshot):
            raise ValueError('Retain the partial evaluation and use a new invocation for changed bytes')
        return snapshot
    if reusable_immutable and (source.stat().st_mode & 0o222) == 0:
        try:
            os.link(source, snapshot)
            return snapshot
        except OSError:
            pass
    shutil.copyfile(source, snapshot)
    snapshot.chmod(0o400)
    return snapshot


def validate_result(result, settings):
    metric = settings['metric']
    value = result.get(metric)
    if result.get('valid') is not True or type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Scorer must return valid=true and a finite ' + metric)
    for key, expected in settings.get('expected', {}).items():
        if result.get(key) != expected:
            raise ValueError('Scoring protocol differs at ' + key)
    if settings.get('coverage_policy') is not None:
        result['strategy_coverage_validation'] = validate_strategy_coverage(result, settings['coverage_policy'])
    return value


def _evaluate(request):
    candidate = Path(request['candidate']).resolve()
    folder = Path(request['evidence']).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / 'RECEIPT.json'
    scope=request.get('scope','development')
    if scope not in ('development','delivery','final'):raise ValueError('Unknown evaluation scope')
    if scope=='delivery' and candidate.is_dir():
        # The Host owns one immutable package format; researchers can supply
        # their complete directory without implementing another archive layer.
        allow_ro = bool(request.get('allow_readonly_symlinks', False))
        forbidden = [Path(r).resolve() for r in (request.get('forbidden_symlink_roots') or []) if r]
        from rsi_ml.type_c_validator import EXCLUDED_NAMES as _DELIV_EXCLUDED
        with tempfile.TemporaryDirectory(prefix='delivery-input-',dir=folder) as staging:
            archive=Path(staging)/(candidate.name+'.zip')
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as bundle:
                for source in sorted(candidate.rglob('*')):
                    rel_parts = source.relative_to(candidate).parts
                    if any(part in _DELIV_EXCLUDED for part in rel_parts):
                        continue
                    if source.is_symlink():
                        target = source.resolve(strict=False)
                        if any(target.is_relative_to(f) for f in forbidden):
                            raise ValueError('Symlink targets forbidden root: ' + str(source))
                        if not source.exists():
                            raise ValueError('Broken symlink in delivery bundle: ' + str(source))
                        if allow_ro and not target.is_relative_to(candidate):
                            continue
                    if not source.is_file():continue
                    info=zipfile.ZipInfo(source.relative_to(candidate).as_posix())
                    info.external_attr=(source.stat().st_mode & 0xffff)<<16
                    with source.open('rb') as incoming, bundle.open(info,'w',force_zip64=True) as outgoing:
                        shutil.copyfileobj(incoming,outgoing)
            return _evaluate({**request,'candidate':str(archive),'original_candidate':str(candidate)})
    settings={**request['evaluation']}
    if scope=='final':settings['known_results']=[]
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt.get('scope','development')!=scope:
            raise ValueError('Existing receipt belongs to a different evaluation scope')
        if not receipt.get('valid') or not same_file(candidate, receipt['candidate']):
            raise ValueError('Existing evaluation belongs to different or invalid candidate bytes')
        if (receipt['metric'], receipt['mode'], receipt['protocol']) != (settings['metric'], settings['mode'], settings.get('expected', {})):
            raise ValueError('Existing evaluation uses a different scoring protocol')
        if receipt.get('coverage_policy') != settings.get('coverage_policy'):
            raise ValueError('Existing evaluation uses a different strategy coverage policy')
        validate_result(receipt['results'], settings)
        if scope == 'delivery' and not same_file(request['development_candidate'], receipt['development_candidate']):
            raise ValueError('Delivery receipt belongs to a different development candidate')
        return receipt
    snapshot = folder / 'candidate' / candidate.name
    if snapshot.exists() and not same_file(candidate, snapshot):
        raise ValueError('Retain the partial evaluation and use a new invocation for changed bytes')
    compare_source = snapshot if snapshot.exists() else candidate
    started = time.time()
    result = None
    provenance = None
    reusable_source = None
    for prior in settings.get('known_results', []):
        original = Path(prior['candidate'])
        if not original.is_file() or not same_file(compare_source, original):
            continue
        if prior.get('receipt'):
            old_receipt = read(prior['receipt'])
            if (old_receipt['metric'], old_receipt['mode'], old_receipt['protocol']) != (
                    settings['metric'], settings['mode'], settings.get('expected', {})):
                continue
            if old_receipt.get('coverage_policy') != settings.get('coverage_policy'):
                continue
            if scope == 'delivery' and (old_receipt.get('scope') != 'delivery' or
                    not same_file(request['development_candidate'], old_receipt['development_candidate'])):
                continue
            validate_result(old_receipt['results'], settings)
            result = old_receipt['results']
            provenance = {'kind': 'previous_host_receipt', 'receipt': prior['receipt']}
            old_candidate = Path(old_receipt['candidate']) if old_receipt.get('candidate') else original
            reusable_source = (old_candidate if old_candidate.is_file() and same_file(compare_source, old_candidate)
                               else original)
            break
        if scope == 'delivery':
            continue  # Raw historic scores do not establish a bound replayable delivery.
        value = read(prior['result'])
        # Reuse only an explicitly admitted result bound to the actual evaluated file.
        evaluated = Path(value['archive'])
        if not evaluated.is_file() or not same_file(original, evaluated):
            raise ValueError('Admitted replay is not bound to the candidate bytes')
        validate_result(value, settings)
        result = value
        provenance = {'kind': 'admitted_existing_replay', 'result': str(Path(prior['result']).resolve())}
        break
    if not snapshot.exists():
        if reusable_source is not None:
            _freeze_snapshot(reusable_source, snapshot, reusable_immutable=((reusable_source.stat().st_mode & 0o222) == 0))
        else:
            _freeze_snapshot(candidate, snapshot, reusable_immutable=False)
    if result is None:
        deadline = min(request['deadline_epoch'], started + settings.get('timeout_seconds', 3600))
        if deadline <= time.time():
            raise TimeoutError('No original budget remains for candidate evaluation')
        if scope=='final':
            attempt=folder/'FINAL_ATTEMPT.json'
            if attempt.exists():
                raise ValueError('Final evaluation was already attempted; preserve its result or failure')
            save(attempt,{'candidate':str(snapshot),'started_epoch':time.time(),
                          'protocol':settings.get('expected',{}),'scope':'final'})
        output = folder / 'SCORER_RESULT.json'
        replacements = {'{candidate}': str(snapshot), '{output}': str(output),
                        '{workspace}': request['workspace']}
        if request.get('development_candidate'):
            replacements['{development_candidate}'] = request['development_candidate']
        command = settings['command']
        for key, value in replacements.items():
            command = [part.replace(key, value) for part in command]
        save(folder / 'COMMAND.json', {'argv': command, 'deadline_epoch': deadline})
        process = None
        try:
            with (folder / 'scorer.log').open('w') as log:
                process = subprocess.Popen(command, cwd=request['workspace'], stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                save(folder / 'PROCESS.json', {'pid': process.pid, 'command': command})
                code = process.wait(timeout=max(.1, deadline - time.time()))
            if code:
                raise ValueError('Host scorer failed with exit code ' + str(code))
            result = read(output)
            provenance = {'kind': 'host_scorer_execution', 'result': str(output)}
        finally:
            if process is not None and process.poll() is None:
                terminate_tree(process.pid)
                process.wait(timeout=3)
    value = validate_result(result, settings)
    receipt = {'schema_version': 1,'scope':scope,'valid': True, 'candidate': str(snapshot),
        'original_candidate': request.get('original_candidate',str(candidate)), 'metric': settings['metric'],
        'mode': settings['mode'], 'value': value, 'results': result,
        'protocol': settings.get('expected', {}), 'provenance': provenance,
        'started_epoch': started, 'ended_epoch': time.time()}
    if settings.get('coverage_policy') is not None:
        receipt['coverage_policy'] = settings['coverage_policy']
    if scope == 'delivery':
        receipt['development_candidate'] = request['development_candidate']
    save(receipt_path, receipt)
    return receipt


def evaluate(request):
    """Keep a useful development score even when its delivery is incomplete."""
    receipt = _evaluate(request)
    settings = request.get('delivery_validation')
    if not settings:
        return receipt
    if request.get('scope', 'development') != 'development':
        raise ValueError('Delivery qualification is separate from private final evaluation')
    folder = Path(request['evidence']) / 'delivery'
    delivery = {'valid': False, 'candidate': None, 'receipt': str(folder / 'RECEIPT.json')}
    try:
        if request.get('delivery_input_error'):
            raise ValueError(request['delivery_input_error'])
        deliv_req = {'candidate': request.get('delivery_candidate') or request['candidate'],
            'development_candidate': receipt['candidate'], 'evaluation': settings,
            'scope': 'delivery', 'evidence': str(folder), 'workspace': request['workspace'],
            'deadline_epoch': request['deadline_epoch']}
        if request.get('allow_readonly_symlinks'):
            deliv_req['allow_readonly_symlinks'] = True
        if request.get('forbidden_symlink_roots'):
            deliv_req['forbidden_symlink_roots'] = list(request['forbidden_symlink_roots'])
        result = _evaluate(deliv_req)
        if result['value'] != 1:
            raise ValueError('Delivery validator must report delivery_valid=1')
        delivery.update(valid=True, candidate=result['candidate'], results=result['results'])
    except (OSError, ValueError, KeyError, TimeoutError, subprocess.TimeoutExpired) as error:
        delivery['reason'] = str(error)
        delivery['reason_code'] = getattr(error, 'reason_code', 'DELIVERY_INCOMPLETE')
        save(folder / 'REJECTION.json', {'valid': False, 'reason': str(error),
            'reason_code':delivery['reason_code'], 'ended_epoch': time.time()})
    receipt['delivery'] = delivery
    save(Path(request['evidence']) / 'RECEIPT.json', receipt)
    return receipt


def save_candidate(request):
    """Register existing outputs immediately, before a narrative/native turn ends.

    No model, replay or score runs here. The existing Host evaluation still
    decides whether the saved checkpoint can enter final selection.
    """
    workspace = Path(request['workspace']).resolve()
    def owned(value):
        value = Path(value)
        value = (workspace/value).resolve() if not value.is_absolute() else value.resolve()
        if not value.is_relative_to(workspace):
            raise ValueError('Saved candidate paths must belong to the task workspace')
        return value
    candidate = owned(request['candidate'])
    delivery = owned(request['delivery_path'])
    if not candidate.is_file() or not (delivery.is_file() or delivery.is_dir()):
        raise ValueError('Save existing development predictions and a delivery directory/archive')
    task_id = request['task_id']
    if not isinstance(task_id, str) or not task_id:
        raise ValueError('Save the actual task_id')
    action = request.get('action', 'checkpoint')
    if action not in ('checkpoint', 'finish'):
        raise ValueError('Saved candidate action must be checkpoint or finish')
    result = {'schema_version':1, 'task_id':task_id, 'action':action, 'status':'completed',
        'conclusion':'Candidate files registered; Host scoring and delivery qualification pending.',
        'reason':'Saved before the native report finishes; no score or delivery success is claimed.',
        'evidence_level':'unverified_candidate', 'evaluation':{'config':None, 'results':None},
        'negative_findings':[], 'artifacts':[str(candidate), str(delivery)],
        'raw_records':request.get('raw_records', []),
        'candidate':{'path':str(candidate), 'delivery_path':str(delivery)},
        'next_plan':request.get('next_plan'), 'saved_epoch':time.time()}
    save(workspace/'CANDIDATE_CHECKPOINT.json', result)
    save(workspace/'RETURN.json', result)
    return result


def prepare_startpoint(request):
    folder = Path(request['evidence']).resolve()
    receipts = []
    failures = []
    for entry in request['candidates']:
        try:
            evaluation_request = {'candidate': entry['candidate'], 'evaluation': request['evaluation'],
                'workspace': entry['startpoint'], 'evidence': str(folder / entry['id']),
                'deadline_epoch': request['deadline_epoch']}
            if request.get('delivery_validation'):
                evaluation_request.update(delivery_candidate=entry.get('delivery_path'),
                                          delivery_validation=request['delivery_validation'])
            receipt = evaluate(evaluation_request)
            if not Path(entry['startpoint']).is_dir():
                raise ValueError('A usable source/startpoint directory is required')
            receipts.append({**entry, 'evaluation': receipt,
                             'host_evaluation':str(folder / entry['id'] / 'RECEIPT.json')})
        except (OSError, ValueError, KeyError, TimeoutError, subprocess.TimeoutExpired) as error:
            failures.append({'id': entry['id'], 'source_ref': entry.get('source_ref'), 'reason': str(error)})
    if not receipts:
        raise ValueError('No candidate passed the shared Host evaluation')
    reverse = request['evaluation']['mode'] == 'max'
    receipts.sort(key=lambda row: ((-1 if reverse else 1) * row['evaluation']['value'], row['id']))
    public = next((row for row in receipts if row.get('role') == 'public'), None)
    initial = next((row for row in receipts if row.get('role') == 'initial'), None)
    frontiers={name:{'value':None,'metric':request['evaluation']['metric'],'verified':False,
                    'verification':'not_supplied'} for name in
               ('reproduced_public_best','public_page_best','leaderboard_best')}
    for name in ('public_page_best','leaderboard_best'):
        value=request.get('frontiers',{}).get(name)
        if value:
            score=value.get('value')
            if score is not None and (type(score) not in (int,float) or not math.isfinite(score)):
                raise ValueError('Frontier scores must be finite or explicitly unknown')
            frontiers[name]={**frontiers[name],**value}
    if public:
        frontiers['reproduced_public_best']={'value':public['evaluation']['value'],
            'metric':public['evaluation']['metric'],'verified':True,'verification':'host_replay',
            'scope':'Best within admitted public candidate pool; global coverage is not established',
            'candidate':public['candidate'],'provenance':public['evaluation']['provenance']}
    source_coverage = dict(request.get('source_coverage', {}))
    competition = request.get('competition')
    if competition and request.get('check_public_frontier', True):
        discovery = request.get('public_discovery')
        if discovery is None:
            from rsi_ml.baseline_sources import PublicCodeClient, _web_code_list
            direction = 'higher' if reverse else 'lower'
            try:
                discovery = PublicCodeClient().discover(competition, direction=direction, max_pages=1)
            except Exception:
                discovery = _web_code_list(competition, direction, limit=20)
        discovered = discovery.get('candidates') or []
        source_coverage['live_public_discovery'] = {
            'competition': competition,
            'fetched_at': discovery.get('fetched_at'),
            'top_candidates': [{'ref': c.get('ref'), 'public_score': c.get('public_score'),
                                'code_url': c.get('code_url'), 'title': c.get('title')}
                               for c in discovered[:5]],
        }
        if discovered and isinstance(discovered[0].get('public_score'), (int, float)) and math.isfinite(discovered[0]['public_score']):
            top = discovered[0]
            frontiers['public_page_best'] = {
                'value': top['public_score'],
                'metric': request['evaluation']['metric'],
                'verified': False,
                'verification': 'live_code_list_badge',
                'ref': top.get('ref'),
                'code_url': top.get('code_url'),
                'fetched_at': discovery.get('fetched_at'),
            }
    best=receipts[0]
    frontiers['reproduced_best']={'value':best['evaluation']['value'],'metric':best['evaluation']['metric'],
        'metric_family':request['evaluation'].get('metric_family'),
        'verified':True,'verification':'host_replay','candidate_id':best['id'],'candidate':best['candidate'],
        'source':best['evaluation']['provenance'],
        'input_conditions':best.get('input_conditions',{'protocol':best['evaluation']['protocol']}),
        'reproduction_scope':best.get('reproduction_scope','Actual admitted candidate bytes under the stated protocol')}
    page_val = frontiers['public_page_best'].get('value')
    if isinstance(page_val, (int, float)) and math.isfinite(page_val):
        sign = 1 if reverse else -1
        gap = sign * (page_val - best['evaluation']['value'])
        tolerance = float(request.get('public_frontier_tolerance', 0.0))
        behind = gap > tolerance
        frontiers['public_frontier_gap'] = gap
        frontiers['startpoint_behind_public_badge'] = behind
        require_current = request.get('require_current_public_frontier',
                                      bool(competition) and not request.get('allow_stale_startpoint', False))
        if require_current and behind:
            top_ref = frontiers['public_page_best'].get('ref')
            admitted_refs = {row.get('source_ref') or row.get('id') for row in receipts}
            excluded_refs = set((request.get('excluded_public_refs') or {}).keys())
            failed_refs = {row.get('source_ref') or row.get('id') for row in failures}
            if not top_ref or top_ref not in (admitted_refs | excluded_refs | failed_refs):
                raise ValueError(
                    f"Startpoint {best['id']} ({best['evaluation']['value']}) trails live public code badge "
                    f"{top_ref or 'unknown'} ({page_val}); evaluate/admit the current public frontier or "
                    "record an explicit exclusion before binding a run"
                )
    references=request.get('frontiers',{}).get('reported_references',[])
    for reference in references:
        score=reference.get('value')
        if score is not None and (type(score) not in (int,float) or not math.isfinite(score)):
            raise ValueError('Reported reference scores must be finite or unknown')
    frontiers['reported_references']=[{'metric':None,'input_conditions':None,'split':None,'fine_tuned':None,
        'precision':None,'source':None,'verified':False,**reference} for reference in references]
    manifest = {'schema_version': 1, 'status': 'ready', 'selected': receipts[0],
        'baselines': {'initial': initial, 'public': public}, 'candidates': receipts,
        'unverified': failures, 'source_coverage': source_coverage,
        'evaluation': request['evaluation'],'frontiers':frontiers,'prepared_epoch': time.time()}
    save(request['output'], manifest)
    return manifest


def gain_report(receipt, manifest):
    baselines = manifest.get('baselines', {})
    initial = baselines.get('initial')
    public = baselines.get('public')
    starting_point = manifest.get('selected')
    refs = [row['evaluation'] for row in (initial, public, starting_point) if row]
    if any(row['metric'] != receipt['metric'] or row['mode'] != receipt['mode'] or
           row['protocol'] != receipt['protocol'] for row in refs):
        raise ValueError('Gain comparisons require the same scoring protocol')
    old = initial['evaluation']['value'] if initial else None
    frontier = public['evaluation']['value'] if public else None
    start = starting_point['evaluation']['value'] if starting_point else None
    sign = 1 if receipt['mode'] == 'max' else -1
    return {'status': 'comparable_development_scores' if initial and public else 'partial_reference_coverage',
        'initial': old, 'public_baseline': frontier,'starting_point':start,
        'candidate': receipt['value'], 'total_gain': sign * (receipt['value'] - old) if old is not None else None,
        'public_gain': sign * (frontier - old) if frontier is not None and old is not None else None,
        'research_gain': sign * (receipt['value'] - frontier) if frontier is not None else None,
        'gain_over_startpoint': sign * (receipt['value']-start) if start is not None else None,
        'interpretation': 'Arithmetic differences against frozen references; empirical uncertainty and causal attribution need the original evidence.'}


def _link_or_copy_readonly(source, destination):
    mode = source.stat().st_mode
    if mode & 0o222:
        try:
            source.chmod((mode & ~0o222) | 0o400)
        except OSError:
            pass
    if (source.stat().st_mode & 0o222) == 0:
        try:
            os.link(source, destination)
            return 'hardlink'
        except OSError:
            pass
    shutil.copyfile(source, destination)
    destination.chmod(0o444)
    return 'copy'


def publish_shared(request):
    """Publish write-once read-only workspace outputs into a run-level shared cache."""
    workspace = Path(request['workspace']).resolve()
    shared_root = Path(request['shared_root']).resolve()
    task_id = str(request.get('task_id') or '')
    if not task_id:
        raise ValueError('Shared artifact publication requires task_id')
    items = request.get('items')
    if items is None and request.get('name') and request.get('path'):
        items = [{'name': request['name'], 'path': request['path']}]
    if not isinstance(items, list) or not items:
        raise ValueError('Declare shared artifact items to publish')
    shared_root.mkdir(parents=True, exist_ok=True)
    manifests_dir = shared_root / '.manifests'
    manifests_dir.mkdir(exist_ok=True)
    published = []
    name_re = re.compile(r'^(?!\.\.?$)[A-Za-z0-9._-]{1,64}$')
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not isinstance(item.get('path'), (str, Path)):
            raise ValueError('Each shared item requires string name and path')
        name = item['name']
        if not name_re.fullmatch(name):
            raise ValueError('Invalid shared artifact name: ' + name)
        raw_path = Path(item['path'])
        raw_full = workspace / raw_path if not raw_path.is_absolute() else raw_path
        if raw_full.is_symlink():
            raise ValueError('Shared artifact must not be a symlink: ' + str(raw_path))
        source = raw_full.resolve()
        if not source.is_relative_to(workspace) or source == workspace:
            raise ValueError('Shared artifact must belong to a subdirectory/file inside the task workspace')
        if not source.exists():
            raise ValueError('Missing shared artifact source: ' + str(raw_path))
        if any(p.is_symlink() for p in ([source] if source.is_file() else [source, *source.rglob('*')])):
            raise ValueError('Shared artifact must not contain symlinks: ' + str(raw_path))
        target = shared_root / name
        if target.exists() or target.is_symlink():
            raise ValueError('Shared artifact already exists: ' + name)
        file_count = 0
        total_bytes = 0
        modes = {}
        with tempfile.TemporaryDirectory(prefix='shared-stage-', dir=shared_root) as staging:
            staged = Path(staging) / name
            if source.is_file():
                mode = _link_or_copy_readonly(source, staged)
                modes[mode] = modes.get(mode, 0) + 1
                file_count = 1
                total_bytes = source.stat().st_size
            else:
                staged.mkdir()
                for entry in sorted(source.rglob('*')):
                    rel = entry.relative_to(source)
                    dst = staged / rel
                    if entry.is_dir():
                        dst.mkdir(parents=True, exist_ok=True)
                    elif entry.is_file():
                        mode = _link_or_copy_readonly(entry, dst)
                        modes[mode] = modes.get(mode, 0) + 1
                        file_count += 1
                        total_bytes += entry.stat().st_size
            staged.rename(target)
        manifest = {
            'schema_version': 1,
            'name': name,
            'task_id': task_id,
            'target': str(target),
            'source': str(source),
            'kind': 'file' if source.is_file() else 'dir',
            'files': file_count,
            'bytes': total_bytes,
            'transfer_modes': modes,
            'published_epoch': time.time(),
        }
        save(manifests_dir / (name + '.json'), manifest)
        published.append(manifest)
    return {'status': 'published', 'shared_root': str(shared_root), 'published': published}


def main(operation, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args(argv)
    request = read(args.request)
    def interrupted(*_):
        raise InterruptedError('Owned Host evaluation interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        if operation == 'save-candidate':
            result = save_candidate(request)
            print(json.dumps({'status':'registered', 'host_qualified':False, 'task_id':result['task_id']}))
        elif operation == 'publish-shared':
            result = publish_shared(request)
            print(json.dumps(result))
        else:
            result = prepare_startpoint(request) if operation == 'prepare-startpoint' else evaluate(request)
            print(json.dumps({'status': 'ready', 'valid': result.get('valid'), 'value': result.get('value')}))
        return 0
    except (OSError, ValueError, KeyError, TimeoutError, subprocess.TimeoutExpired) as error:
        evidence = request.get('evidence') or str(Path(request['workspace'])/'artifacts/candidate-save')
        save(Path(evidence) / 'ERROR.json', {'status': 'failed',
            'error_type': type(error).__name__, 'reason': str(error), 'ended_epoch': time.time()})
        return 1
