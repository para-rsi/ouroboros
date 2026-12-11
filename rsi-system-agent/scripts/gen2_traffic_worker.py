"""Trusted Traffic scorer process. Candidate entry points run only in a child namespace."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

import replay_execute
import score_dev
from delivery_validate import receipts, validate
from prepare_state import keys_from_mask
from replay_common import FIXTURES, GRADER, HISTORY, PANELS, PRIVATE, QUEUE_KEYS, STATE_KEYS, STATIC, prediction_keys
from seal_case import verify
from gen2_harness.predictions import check_finite_predictions

DEV_START = '2030_11_12'
DEV_CUTOFF = '2030_11_19'
DEV_END = '2030_11_30'


def isolated_replay(candidate, data, output, task, filename, threads, log, history=None):
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='replay-ns-', dir=output.parent) as folder:
        scratch = Path(folder)
        for name in ('root', 'policy', 'state/home', 'state/claude', 'state/codex/.agent-home', 'state/pi/.agent-home'):
            (scratch / name).mkdir(parents=True, exist_ok=True)
        mounts = {candidate: 'candidate', data: 'data', GRADER / 'runtime': 'traffic-runtime'}
        if history is not None:
            mounts[history] = 'history'
        command = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--net', '--pid',
                   '--fork', '--kill-child=KILL', '/bin/bash', os.environ['GEN2_NAMESPACE'], str(scratch / 'root'),
                   str(output), str(scratch / 'state'), str(scratch / 'policy'), os.environ['GEN2_RUNTIME'],
                   '-', '-', '2', '65536', '1', '',
                   '--', os.environ['GEN2_LOCKED_PYTHON'], 'usr/bin/python3.10']
        for source, mount in mounts.items():
            command.extend((str(source), mount))
        command.extend(('--', '/usr/bin/env', 'HOME=/tmp', 'PYTHONPATH=/traffic-runtime', 'PYTHONHASHSEED=0',
                        f'TF_HELPER_THREADS={threads}', 'OPENBLAS_NUM_THREADS=1', f'OMP_NUM_THREADS={threads}',
                        'MKL_NUM_THREADS=1', 'ARROW_NUM_THREADS=1', '/usr/bin/python3.10', '-B',
                        '/candidate/replay.py', task, '--data', '/data', '--out', '/out/' + filename))
        with log.open('wb') as stream:
            subprocess.run(command, env={'PATH': '/usr/sbin:/usr/bin', 'LANG': 'C.UTF-8',
                                         'GEN2_PIN_CPU': os.environ.get('GEN2_PIN_CPU', '0')}, cwd='/',
                           stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=3600)
    path = output / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'{task} did not produce a regular {filename}')
    return path


def copy_tree(source, destination):
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        raise FileNotFoundError(source)


def prepare_dev(output):
    data, truth = output / 'data', output / 'truth'
    keys = []
    for panel in PANELS:
        corridor = Path('corridors') / panel
        for root in (data, truth):
            copy_tree(STATIC / corridor / 'network', root / corridor / 'network')
        source = HISTORY / corridor / 'train'
        for item in sorted(source.glob('*/*/*.parquet')):
            day = item.stem[-10:]
            # The frozen T0 loader obtains link ordering from the June release.
            if day != '2030_06_01' and not DEV_START <= day <= DEV_END:
                continue
            relative = item.relative_to(source)
            if day < DEV_CUTOFF:
                dest = data / corridor / 'train' / relative
            elif relative.parts[0] == 'mainline_states':
                dest = truth / corridor / 'train' / relative
            else:
                dest = data / corridor / 'target' / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, dest)
            if day >= DEV_CUTOFF and relative.parts[0] == 'mainline_states_masked':
                score_view = truth / corridor / 'train' / relative
                score_view.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, score_view)
        keys.append(keys_from_mask(data / corridor / 'target/mainline_states_masked', panel))
    keys = pd.concat(keys, ignore_index=True)
    if keys.empty or keys.duplicated(STATE_KEYS).any():
        raise ValueError('Development keys are empty or duplicated')
    keys.to_parquet(data / 'key.parquet', index=False)
    return {'rows': len(keys)}


def _aggregate_error_slices(panel_regime_rows):
    """Build strictly aggregate, non-leaky Traffic dev error slices from score_state_panel rows."""
    if not panel_regime_rows:
        return None
    df = pd.DataFrame(panel_regime_rows)

    def _pooled_rmse(sub, col):
        n_total = int(sub['n_target_cells'].sum())
        if n_total <= 0:
            return None
        sq_sum = float(((sub[col].astype(float) ** 2) * sub['n_target_cells'].astype(float)).sum())
        return round((sq_sum / n_total) ** 0.5, 4)

    # Match score_dev.py macro aggregation: panel -> corridor -> overall/regime
    corridor_regime = (
        df.groupby(['corridor', 'regime'], sort=True)[['S_state', 'S_speed', 'S_flow']]
        .mean()
        .reset_index()
    )

    by_regime = {}
    for regime, r_sub in df.groupby('regime', sort=True):
        cr_sub = corridor_regime[corridor_regime['regime'] == regime]
        by_regime[str(regime)] = {
            'S_state': round(float(cr_sub['S_state'].mean()), 6),
            'S_speed': round(float(cr_sub['S_speed'].mean()), 6),
            'S_flow': round(float(cr_sub['S_flow'].mean()), 6),
            'speed_rmse_kmh': _pooled_rmse(r_sub, 'rmse_speed_kmh'),
            'flow_rmse_vph_per_lane': _pooled_rmse(r_sub, 'rmse_flow_vph_per_lane'),
            'n': int(r_sub['n_target_cells'].sum()),
        }

    by_corridor = {}
    for corridor, c_sub in df.groupby('corridor', sort=True):
        cr_sub = corridor_regime[corridor_regime['corridor'] == corridor]
        by_corridor[str(corridor)] = {
            'S_state': round(float(cr_sub['S_state'].mean()), 6),
            'S_speed': round(float(cr_sub['S_speed'].mean()), 6),
            'S_flow': round(float(cr_sub['S_flow'].mean()), 6),
            'speed_rmse_kmh': _pooled_rmse(c_sub, 'rmse_speed_kmh'),
            'flow_rmse_vph_per_lane': _pooled_rmse(c_sub, 'rmse_flow_vph_per_lane'),
            'n': int(c_sub['n_target_cells'].sum()),
        }

    worst = []
    for row in sorted(panel_regime_rows, key=lambda r: float(r['S_state']))[:5]:
        worst.append({
            'corridor': str(row['corridor']),
            'panel': str(row['panel']),
            'regime': str(row['regime']),
            'S_state': round(float(row['S_state']), 6),
            'S_speed': round(float(row['S_speed']), 6),
            'S_flow': round(float(row['S_flow']), 6),
            'speed_rmse_kmh': round(float(row['rmse_speed_kmh']), 4),
            'flow_rmse_vph_per_lane': round(float(row['rmse_flow_vph_per_lane']), 4),
            'n': int(row['n_target_cells']),
        })

    return {
        'by_regime': by_regime,
        'by_corridor': by_corridor,
        'worst_slices': worst,
    }


def measure(candidate, output, dev):
    data = dev / 'data'
    keys = pd.read_parquet(data / 'key.parquet')
    predictions = isolated_replay(candidate, data, output / 'predictions', 'state', 'state.parquet', 4,
                                  output / 'replay.log')
    aligned = prediction_keys(pd.read_parquet(predictions), keys, STATE_KEYS, ['speed_kmh', 'flow_vph'], 'development')
    aligned['timestamp'] = pd.to_datetime(aligned.timestamp, utc=True)
    panels = []
    panel_regime_rows = []
    for panel, corridor in PANELS.items():
        details = score_dev.score_state_panel(panel, dev / 'truth', 'train', aligned)
        row = next(row for row in details if row['level'] == 'panel')
        pr_rows = [detail for detail in details if detail['level'] == 'panel_regime']
        if (any(not detail['n_target_cells'] for detail in pr_rows)
                or row['n_missing_predictions'] or row['n_invalid_truth']):
            raise ValueError('Development score has incomplete predictions')
        panels.append({'corridor': corridor, 'S_state': row['S_state']})
        for detail in pr_rows:
            panel_regime_rows.append({
                'corridor': corridor,
                'panel': panel,
                'regime': detail['regime'],
                'S_state': float(detail['S_state']),
                'S_speed': float(detail['S_speed']),
                'S_flow': float(detail['S_flow']),
                'rmse_speed_kmh': float(detail['rmse_speed_kmh']),
                'rmse_flow_vph_per_lane': float(detail['rmse_flow_vph_per_lane']),
                'n_target_cells': int(detail['n_target_cells']),
            })
    score = pd.DataFrame(panels).groupby('corridor').S_state.mean().mean()
    error_slices = _aggregate_error_slices(panel_regime_rows)
    return {'score': float(score), 'rows': len(keys), 'error_slices': error_slices}


def blackout_probe(candidate, output):
    data = output / 'blackout-data'
    step = pd.Timedelta(minutes=5)
    slots = pd.date_range(DEV_CUTOFF.replace('_', '-') + ' 12:00', periods=5, freq=step, tz='UTC')
    values = ['speed_kmh', 'flow_vph']
    keys = []
    for panel in PANELS:
        corridor = Path('corridors') / panel
        copy_tree(STATIC / corridor / 'network', data / corridor / 'network')
        source = HISTORY / corridor / 'train'
        for day in ('2030_06_01', '2030_11_18', DEV_CUTOFF):
            for item in sorted(source.glob(f'*/*/*_{day}.parquet')):
                relative = item.relative_to(source)
                if day != DEV_CUTOFF:
                    dest = data / corridor / 'train' / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(item, dest)
                elif relative.parts[0] != 'mainline_states':
                    frame = pd.read_parquet(item)
                    time = pd.to_datetime(frame.timestamp, utc=True)
                    frame = frame.loc[time.between(slots[0] - step, slots[-1] + step)].copy()
                    blind = time.loc[frame.index].isin(slots)
                    sensors = frame.columns.intersection([*values, 'occupancy', 'density_occ_linear_vehpkm'])
                    frame.loc[blind, sensors] = float('nan')
                    if relative.parts[0] == 'mainline_states_masked':
                        rows = frame.loc[blind & frame.is_score_eligible.eq(1), STATE_KEYS[1:]]
                        if rows.timestamp.nunique() != len(slots):
                            raise ValueError(f'Blackout fixture lacks eligible keys for all slots in {panel}')
                        keys.append(rows.assign(panel=panel))
                    dest = data / corridor / 'target' / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    frame.to_parquet(dest, index=False)
    expected = pd.concat(keys, ignore_index=True)[STATE_KEYS]
    expected.to_parquet(data / 'key.parquet', index=False)
    path = isolated_replay(candidate, data, output / 'blackout', 'state', 'state.parquet', 2, output / 'blackout.log')
    predictions = pd.read_parquet(path)
    check_finite_predictions(predictions, values, expected_rows=len(expected))
    prediction_keys(predictions, expected, STATE_KEYS, values, 'blackout state')
    return {'blackout_rows_checked': len(expected), 'blackout_slots_checked': len(slots)}


def probe(candidate, output, lock):
    _, prior_queue, _ = receipts(PRIVATE / 'runs/T0')
    window = next(row for row in json.loads((FIXTURES / 'queue_windows.json').read_text())
                  if row['split'] == 'validation')
    base = FIXTURES / 'queue' / window['window_id']
    keys = pd.read_csv(base / 'full/keys.csv', dtype=str)
    predictions = []
    for view in ('full', 'cut'):
        path = isolated_replay(candidate, base / view, output / view, 'queue', 'queue.csv', 1,
                               output / (view + '.log'), history=FIXTURES / 'queue_history')
        predictions.append(prediction_keys(pd.read_csv(path, dtype=str), keys, QUEUE_KEYS, ['queue_pred'], view))
    if not predictions[0].queue_pred.equals(predictions[1].queue_pred):
        raise ValueError('Sealed queue probe failed prefix invariance')
    return {**blackout_probe(candidate, output), 'queue_cells_checked': len(keys), 'queue_prefix_invariant': True,
            'official_rows': lock['official_delivery']['rows'], 't0_receipt_windows': prior_queue['windows']}


def final(candidate, output):
    replay_execute.sandbox = isolated_replay
    score_dev.link_tree = copy_tree
    replay_execute.run_state(candidate, output, threads=4, workers=2)
    replay_execute.run_queue(candidate, output, workers=4)
    replay_execute.run_odme(candidate, output, threads=4)
    validate(output, submission=None)
    score_dev.score(output, output / 'SCORE.json', workers=3)
    delivery = json.loads((output / 'DELIVERY.json').read_bytes())
    return {'delivery_valid': delivery['valid'], 'official_rows': delivery['rows'],
            'queue_prefix_invariant': delivery['task2_prefix_invariance']['post_T_changed_cells'] == 0,
            'score': json.loads((output / 'SCORE.json').read_bytes())['S_state']}


if __name__ == '__main__':
    mode, inventory, destination, *args = sys.argv[1:]
    output = Path(destination)
    lock = verify(inventory == 'full')
    if mode == 'prepare':
        receipt = prepare_dev(output)
    elif mode == 'development':
        receipt = measure(Path(args[0]), output, Path(args[1]))
    elif mode == 'probe':
        try:
            receipt = probe(Path(args[0]), output, lock)
        except ValueError as error:
            print(f'Traffic probe rejected: {error}', file=sys.stderr)
            sys.exit(2)
    elif mode == 'final':
        receipt = final(Path(args[0]), output)
    else:
        raise ValueError('Unknown Traffic scoring mode')
    (output / 'GEN2_JUDGE.json').write_text(json.dumps(receipt, allow_nan=False))
