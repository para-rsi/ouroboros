"""Evaluate immutable candidates with the task's explicit scorer and reuse receipts."""
import argparse
import json
import math
from pathlib import Path
import signal
import shutil
import subprocess
import tempfile
import time
import zipfile

from rsi_ml.native_execution import read, save, terminate_tree


def same_file(left, right):
    left, right = Path(left), Path(right)
    if left.stat().st_size != right.stat().st_size:
        return False
    if left.resolve() == right.resolve():
        return True
    with left.open('rb') as a, right.open('rb') as b:
        while True:
            block = a.read(1024 * 1024)
            if block != b.read(1024 * 1024):
                return False
            if not block:
                return True


def validate_result(result, settings):
    metric = settings['metric']
    value = result.get(metric)
    if result.get('valid') is not True or type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Scorer must return valid=true and a finite ' + metric)
    for key, expected in settings.get('expected', {}).items():
        if result.get(key) != expected:
            raise ValueError('Scoring protocol differs at ' + key)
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
        with tempfile.TemporaryDirectory(prefix='delivery-input-',dir=folder) as staging:
            archive=Path(staging)/(candidate.name+'.zip')
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as bundle:
                for source in sorted(candidate.rglob('*')):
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
        if scope == 'delivery' and not same_file(request['development_candidate'], receipt['development_candidate']):
            raise ValueError('Delivery receipt belongs to a different development candidate')
        return receipt
    snapshot = folder / 'candidate' / candidate.name
    snapshot.parent.mkdir(exist_ok=True)
    if snapshot.exists():
        if not same_file(candidate, snapshot):
            raise ValueError('Retain the partial evaluation and use a new invocation for changed bytes')
    else:
        shutil.copyfile(candidate, snapshot)
        snapshot.chmod(0o400)
    started = time.time()
    result = None
    provenance = None
    for prior in settings.get('known_results', []):
        original = Path(prior['candidate'])
        if not original.is_file() or not same_file(snapshot, original):
            continue
        if prior.get('receipt'):
            old_receipt = read(prior['receipt'])
            if (old_receipt['metric'], old_receipt['mode'], old_receipt['protocol']) != (
                    settings['metric'], settings['mode'], settings.get('expected', {})):
                continue
            if scope == 'delivery' and (old_receipt.get('scope') != 'delivery' or
                    not same_file(request['development_candidate'], old_receipt['development_candidate'])):
                continue
            validate_result(old_receipt['results'], settings)
            result = old_receipt['results']
            provenance = {'kind': 'previous_host_receipt', 'receipt': prior['receipt']}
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
        result = _evaluate({'candidate': request.get('delivery_candidate') or request['candidate'],
            'development_candidate': receipt['candidate'], 'evaluation': settings,
            'scope': 'delivery', 'evidence': str(folder), 'workspace': request['workspace'],
            'deadline_epoch': request['deadline_epoch']})
        if result['value'] != 1:
            raise ValueError('Delivery validator must report delivery_valid=1')
        delivery.update(valid=True, candidate=result['candidate'], results=result['results'])
    except (OSError, ValueError, KeyError, TimeoutError, subprocess.TimeoutExpired) as error:
        delivery['reason'] = str(error)
        save(folder / 'REJECTION.json', {'valid': False, 'reason': str(error), 'ended_epoch': time.time()})
    receipt['delivery'] = delivery
    save(Path(request['evidence']) / 'RECEIPT.json', receipt)
    return receipt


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
            failures.append({'id': entry['id'], 'reason': str(error)})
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
    best=receipts[0]
    frontiers['reproduced_best']={'value':best['evaluation']['value'],'metric':best['evaluation']['metric'],
        'metric_family':request['evaluation'].get('metric_family'),
        'verified':True,'verification':'host_replay','candidate_id':best['id'],'candidate':best['candidate'],
        'source':best['evaluation']['provenance'],
        'input_conditions':best.get('input_conditions',{'protocol':best['evaluation']['protocol']}),
        'reproduction_scope':best.get('reproduction_scope','Actual admitted candidate bytes under the stated protocol')}
    references=request.get('frontiers',{}).get('reported_references',[])
    for reference in references:
        score=reference.get('value')
        if score is not None and (type(score) not in (int,float) or not math.isfinite(score)):
            raise ValueError('Reported reference scores must be finite or unknown')
    frontiers['reported_references']=[{'metric':None,'input_conditions':None,'split':None,'fine_tuned':None,
        'precision':None,'source':None,'verified':False,**reference} for reference in references]
    manifest = {'schema_version': 1, 'status': 'ready', 'selected': receipts[0],
        'baselines': {'initial': initial, 'public': public}, 'candidates': receipts,
        'unverified': failures, 'source_coverage': request.get('source_coverage', {}),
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
        result = prepare_startpoint(request) if operation == 'prepare-startpoint' else evaluate(request)
        print(json.dumps({'status': 'ready', 'valid': result.get('valid'), 'value': result.get('value')}))
        return 0
    except (OSError, ValueError, KeyError, TimeoutError, subprocess.TimeoutExpired) as error:
        save(Path(request['evidence']) / 'ERROR.json', {'status': 'failed',
            'error_type': type(error).__name__, 'reason': str(error), 'ended_epoch': time.time()})
        return 1
