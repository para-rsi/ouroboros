"""Focused tests for the selectively ported GPU16 services."""

from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import getpass
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness.contracts import artifact_hash, digest
from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_ops.control_plane import reverse_sockets
from integrations.gen2_ops.kaggle_account import BUILTIN_KAGGLE_DELIVERY_SRC, KaggleProcess
from integrations.gen2_ops.kaggle_bridge import KaggleBridge, PlatformUnavailable, normalize_quota
from integrations.gen2_ops.kaggle_task import AccountPolicy, KaggleTask
from integrations.gen2_ops.proxy_guard import DOWNLOAD_PROXY, SearchTransport, download_environment, enforce_proxy
from integrations.gen2_thin.platform import check_deployment_parity

FIXTURE_HOST = Path('/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host')


def stamp(offset):
    return (datetime.now(timezone.utc) + timedelta(seconds=offset)).isoformat()


def fixture_task(tmp, *, kind='csv', direction='minimize', account='approved-test'):
    root = tmp / 'private'
    root.mkdir(parents=True)
    score = root / 'score.py'
    score.write_text("""import argparse, csv, json
p=argparse.ArgumentParser()
for name in ('oof','test-pred','fixed-split','metric','fold','seed'):
    p.add_argument('--'+name)
args=p.parse_args()
with open(args.oof) as rows:
    first = next(csv.DictReader(rows))
with open('score-runs.txt', 'a') as counter:
    counter.write(first['prediction']+'\\n')
print(json.dumps({'dev_score':float(first['prediction']), 'proxy_score':0.12}))
""")
    directories = {}
    if kind == 'type_c':
        t0 = root / 'baseline'
        t0.mkdir()
        entry = t0 / 'kernel.py'
        entry.write_text("""import argparse, csv
p=argparse.ArgumentParser()
p.add_argument('--sample')
p.add_argument('--output')
args=p.parse_args()
with open(args.sample) as src, open(args.output,'w',newline='') as dst:
    writer=csv.writer(dst)
    writer.writerow(['id','prediction'])
    for row in csv.DictReader(src):
        writer.writerow([row['id'],0.5])
""")
        (t0 / 'weights.txt').write_text('synthetic\n')
        (t0 / 'kernel-metadata.json').write_text(json.dumps(dict(id='approved-test/baseline', title='Baseline',
            code_file='kernel.py', language='python', kernel_type='script', is_private=True, enable_gpu=False,
            enable_internet=False, dataset_sources=['public/example'], competition_sources=['contest'])))
        (root / 'smoke.py').write_text("""import argparse, subprocess, sys
p=argparse.ArgumentParser()
for name in ('bundle','sample','output','assets'):
    p.add_argument('--'+name)
a=p.parse_args()
subprocess.run([sys.executable, a.bundle+'/kernel.py','--sample',a.sample,'--output',a.output],check=True)
""")
        (root / 'sample.csv').write_text('id\n9\n')
        directories = dict(type_c=dict(smoke_entrypoint='smoke.py', smoke_sample='sample.csv',
                                       approved_sources={'dataset_sources': ['public/example']}))
    else:
        t0 = entry = root / 'baseline.py'
        t0.write_text('print("baseline")\n')
    (root / 'dev.csv').write_text('id\n1\n2\n')
    (root / 'test.csv').write_text('id\n3\n4\n')
    (root / 'seed-oof.csv').write_text('id,fold,prediction\n1,2,0.5\n2,2,0.6\n')
    (root / 'seed-test.csv').write_text('id,prediction\n3,0.5\n4,0.6\n')
    write_object(root / 'split.json', dict(development_keys='dev.csv', test_keys='test.csv', t0_oof='seed-oof.csv',
                 t0_test_pred='seed-test.csv', key_columns=['id'], prediction_columns=['prediction'], fold_column='fold',
                 fold=2, seed=42, t0_sha256=artifact_hash(t0)))
    write_object(root / 'VALIDATION_LOCK.json', dict(version='test', data_version='fixture', split_keys=['id'],
                 cutoff=stamp(-10000), primary={'metric': 'score', 'direction': direction},
                 sha256={p.name: digest(p) for p in root.iterdir() if p.is_file()}))
    local = tmp / 'nvme'
    local.mkdir()
    return KaggleTask(competition='contest', type=kind, metric='score', direction=direction, validation_root=str(root),
                      fixed_split='split.json', scorer_entrypoint='score.py', t0_mount=t0.name,
                      t0_entry=entry.name, env_root=str(local / 'env'), auth_mode='gateway', research_deadline=stamp(10000),
                      submission_deadline=stamp(20000), seal_buffer_sec=300, round_id='fixture-1',
                      account_policy={'accounts': {'zhitaoz': 'main', 'approved-test': 'test'}, 'selected_account': account},
                      gpu={'min_free_gib': 1}, model='fixture', model_budget={'max_requests': 2, 'max_output_tokens': 40,
                      'max_cost_usd': '1', 'max_request_cost_usd': '.01'}, **directories).binding(validate_private=lambda path: path.relative_to(tmp), local=local)


class MockKaggle:
    def __init__(self, *, quota=5, disabled=False, disconnect=False, real_stage=None):
        self.quota, self.disabled, self.disconnect = quota, disabled, disconnect
        self.real_stage = real_stage
        self.sent, self.calls = {}, []
        self.version_ready = False
        self.confirmed = []
        self.scored = True

    def stage(self, row, binding):
        assert self.real_stage
        return self.real_stage.stage(row, binding)

    def call(self, operation, row):
        self.calls.append((operation, row.get('id')))
        if operation == 'quota':
            return dict(source='live_kaggle_api', status='ready', competition=row['competition'],
                        remaining_today=self.quota, submissions_disabled=self.disabled, is_kernels_only=row['type'] == 'type_c')
        if operation in ('visibility', 'dataset_status'):
            return {'status': 'ready'}
        if operation == 'create_dataset':
            assert row['dataset_ref'].startswith(row['account'] + '/')
            return {}
        if operation == 'push_kernel':
            return {'version': 7}
        if operation == 'kernel_status':
            assert row['kernel_version'] == 7
            return dict(version=7, status='ready' if self.version_ready else 'pending', filename='submission.csv')
        if operation == 'reconcile':
            return {'ref': self.sent.get(row['message'])}
        if operation == 'submit':
            assert row['message'] not in self.sent
            if row['type'] == 'type_c':
                assert (row['kernel_version'], row['filename']) == (7, 'submission.csv')
            self.sent[row['message']] = 'ref-120'
            if self.disconnect:
                self.disconnect = False
                raise PlatformUnavailable('synthetic_disconnect')
            return {'ref': 'ref-120'}
        if operation == 'score':
            return dict(ref='ref-120', status='scored' if self.scored else 'pending', public_score=.4)
        if operation == 'selection':
            return dict(confirmed_refs=self.confirmed, confirmed_at=time.time(), evidence='fixture platform readback')
        raise AssertionError(operation)


def setup_delivery(tmp, binding, *, candidate='candidate'):
    root = tmp / 'run'
    promote = root / 'host' / 'promoted' / candidate
    promote.mkdir(parents=True)
    if binding.task.type == 'type_c':
        shutil.copytree(binding.t0, promote, dirs_exist_ok=True)
        target, entry, kind = promote, promote / binding.task.t0_entry, 'directory'
    else:
        target = entry = promote / 'submission.csv'
        target.write_text('id,prediction\n3,0.5\n4,0.6\n')
        kind = 'file'
    return root, dict(kind=kind, entry=entry.name, sha256=artifact_hash(target), entry_sha256=digest(entry))


def test_kaggle_quota_and_approval_receipts(tmp_path):
    binding = fixture_task(tmp_path, account='zhitaoz')
    run, identity = setup_delivery(tmp_path, binding)
    approvals = tmp_path / 'approvals.json'
    platform = MockKaggle()
    bridge = KaggleBridge(run, binding, platform, approvals=approvals)
    assert bridge.quota_status()['account_name'] == bridge.quota_status()['selected_account'] == 'zhitaoz'
    assert normalize_quota(dict(source='live_kaggle_api', status='ready', competition='contest',
                                remaining_today=9, submissions_disabled=True), 'contest', 'zhitaoz', 1)['status'] == 'submissions_disabled'
    with pytest.raises(ValueError):
        AccountPolicy({'ZhiTaoZ': 'test'}, 'zhitaoz', 1)
    with pytest.raises(ValueError):
        AccountPolicy({'zhitaoz': 'main'}, 'zhitaoz', 0)
    with pytest.raises(PermissionError):
        bridge.enqueue('candidate', 'mid', identity, account='unapproved')
    queued = bridge.enqueue('candidate', 'mid', identity)
    bridge.tick()
    for extra in ({'account': 'approved-test'}, {'artifact_sha': '0' * 64}, {'expires_at': stamp(-1)}, {}):
        if extra:
            write_object(approvals, {'approvals': [{'artifact_sha': queued['artifact_sha'], 'competition': 'contest',
                         'account': 'zhitaoz', 'action': 'mid', 'round_id': 'fixture-1', 'expires_at': stamp(10000), **extra}]})
        else:
            approvals.unlink()
        bridge.tick()
        assert bridge.submission_status()['items'][0]['blocked_reason'] == 'round_approval_required'
        assert not platform.sent
    write_object(approvals, {'approvals': [{'artifact_sha': queued['artifact_sha'], 'competition': 'contest',
                 'account': 'zhitaoz', 'action': 'mid', 'round_id': 'fixture-1', 'expires_at': stamp(10000)}]})
    platform.disabled = True
    bridge.tick()
    assert bridge.submission_status()['items'][0]['blocked_reason'] == 'submissions_disabled'
    platform.disabled, platform.quota = False, 1
    bridge.tick()
    assert bridge.submission_status()['items'][0]['blocked_reason'] == 'submission_quota_or_final_reserve'
    assert not platform.sent
    platform.quota = 2
    bridge.tick()
    assert bridge.submission_status()['items'][0]['phase'] == 'score_wait'


def test_kaggle_quota_final_write_still_requires_final_approval_on_test_account(tmp_path):
    binding = fixture_task(tmp_path)
    run, identity = setup_delivery(tmp_path, binding)
    platform = MockKaggle(quota=1)
    approvals = tmp_path / 'approvals.json'
    bridge = KaggleBridge(run, binding, platform, approvals=approvals)
    with pytest.raises((ValueError, PermissionError)):
        bridge.enqueue('candidate', 'final', identity)
    write_object(run / 'host/FINAL_SELECTION_RECEIPT.json', {'refs': ['candidate'], 'seats': {'candidate': identity}})
    queued = bridge.enqueue('candidate', 'final', identity)
    receipt = {'artifact_sha': queued['artifact_sha'], 'competition': 'contest', 'account': 'approved-test',
               'action': 'mid', 'round_id': 'fixture-1', 'expires_at': stamp(10000)}
    write_object(approvals, {'approvals': [receipt]})
    bridge.tick()
    bridge.tick()
    assert bridge.submission_status()['items'][0]['blocked_reason'] == 'round_approval_required'
    assert not platform.sent
    write_object(approvals, {'approvals': [{**receipt, 'action': 'final'}]})
    bridge.tick()
    assert bridge.submission_status()['items'][0]['phase'] == 'score_wait'


def test_kaggle_csv_stalled_reconcile_and_platform_confirmation(tmp_path):
    binding = fixture_task(tmp_path)
    run, identity = setup_delivery(tmp_path, binding)
    clock = [time.time()]
    binding = replace(binding, task=replace(binding.task, timeouts={'score_wait': 2, 'submit': 2}))
    platform = MockKaggle(disconnect=True)
    bridge = KaggleBridge(run, binding, platform, clock=lambda: clock[0])
    bridge.enqueue('candidate', 'mid', identity)
    bridge.tick()
    bridge.tick()
    assert bridge.submission_status()['items'][0]['phase'] == 'submit' and len(platform.sent) == 1
    clock[0] += 3
    bridge = KaggleBridge(run, binding, platform, clock=lambda: clock[0])
    bridge.tick()
    assert bridge.submission_status()['items'][0]['phase'] == 'stalled_timeout'
    bridge.tick()
    assert bridge.submission_status()['items'][0]['ref'] == 'ref-120'
    assert bridge.public_results()['candidate']['public_lb_verified'] is None
    platform.scored = False
    clock[0] += 3
    bridge.tick()
    bridge.tick()
    assert bridge.submission_status()['items'][0]['phase'] == 'stalled_timeout'
    platform.scored = True
    bridge.tick()
    assert bridge.public_results()['candidate']['public_lb_verified']['ref'] == 'ref-120'
    assert len([name for name, _ in platform.calls if name == 'submit']) == 1
    local = run / 'host/FINAL_SELECTION_RECEIPT.json'
    write_object(local, {'refs': ['candidate', 'other'], 'seats': {'candidate': identity}})
    bridge.confirm_final()
    official = run / 'host/PLATFORM_FINAL_CONFIRMATION.json'
    assert read_object(official, 'platform confirmation')['accounts'][0]['confirmed_refs'] == []
    platform.confirmed = ['ref-120']
    bridge.confirm_final()
    result = read_object(official, 'platform confirmation')['accounts'][0]
    assert result['confirmed_refs'] == ['ref-120'] and result['unconfirmed_seats'] == ['other']
    assert read_object(local, 'local seal')['refs'] == ['candidate', 'other']


@pytest.mark.parametrize('takeover', [False, True])
def test_kaggle_type_c_real_staging_and_specific_version(tmp_path, monkeypatch, takeover):
    monkeypatch.setattr('integrations.gen2_ops.control_plane.current_host', lambda: 'gpu16')
    binding = fixture_task(tmp_path, kind='type_c')
    run, identity = setup_delivery(tmp_path, binding)
    setup = KaggleProcess(sys.executable, BUILTIN_KAGGLE_DELIVERY_SRC, tmp_path / 'unused',
                          outbox=run / 'kaggle-outbox')
    platform = MockKaggle(real_stage=setup, disconnect=True)
    bridge = KaggleBridge(run, binding, platform)
    bridge.enqueue('candidate', 'mid', identity)
    phases = []
    for _ in range(3):
        bridge.tick()
        phases.append(bridge.submission_status()['items'][0]['phase'])
    assert phases == ['dataset_wait', 'kernel_wait', 'kernel_wait']
    if takeover:
        platform.quota = 1
        write_object(bridge.host / 'FINAL_SELECTION_RECEIPT.json', {'refs': ['candidate'], 'seats': {'candidate': identity}})
        with pytest.raises(PermissionError, match='round_approval_required'):
            bridge.enqueue('candidate', 'final', identity)
        bridge = KaggleBridge(run, binding, platform, allow_test_account_final=True)
        bridge.enqueue('candidate', 'final', identity)
        assert [r['action'] for r in bridge.submission_status()['items']] == ['final']
        assert sum(op == 'create_dataset' for op, _ in platform.calls) == 1
        assert sum(op == 'push_kernel' for op, _ in platform.calls) == 1
    platform.version_ready = True
    bridge.tick()
    assert bridge.submission_status()['items'][0]['phase'] == 'submit'
    bridge.tick()
    bridge = KaggleBridge(run, binding, platform)
    bridge.tick()
    assert bridge.submission_status()['items'][0]['phase'] == 'score_wait'
    bridge.tick()
    row = bridge.submission_status()['items'][0]
    assert row['phase'] == 'scored' and row['kernel_version'] == 7 and row['ref'] == 'ref-120'
    assert len([name for name, _ in platform.calls if name == 'submit']) == 1


def test_kaggle_type_c_visibility_reads_sdk_dataset_files(monkeypatch):
    from integrations.gen2_ops.kaggle_account import _sdk

    monkeypatch.syspath_prepend(str(BUILTIN_KAGGLE_DELIVERY_SRC))
    response = SimpleNamespace(dataset_files=[SimpleNamespace(name='fixture.txt')])
    client = SimpleNamespace(get_config_value=lambda _name: 'approved-test', CONFIG_NAME_USER='username',
                             dataset_list_files=lambda _ref, *, page_size: response)
    monkeypatch.setitem(sys.modules, 'kaggle', SimpleNamespace(api=client))
    item = {'account': 'approved-test', 'competition': 'contest',
            'sources': {'dataset_sources': ['public/example'], 'model_sources': [], 'kernel_sources': []}}
    assert _sdk('visibility', item) == {'status': 'ready'}
    response.dataset_files.clear()
    assert _sdk('visibility', item) == {'rejection': 'external_source_inaccessible'}


def test_proxy_search_never_retries_direct_or_follows_redirect(monkeypatch):
    monkeypatch.setattr('integrations.gen2_ops.proxy_guard.gpu16_only', lambda: None)
    operations = []

    class Connection:
        def __init__(self, host, port, *, timeout):
            operations.append(('proxy', host, port))

        def set_tunnel(self, host, port):
            operations.append(('tunnel', host, port))

        def request(self, method, path, **_):
            operations.append((method, path))

        @contextmanager
        def getresponse(self):
            yield SimpleNamespace(status=302)

        def close(self):
            pass

    transport = SearchTransport(connection=Connection)
    with pytest.raises(RuntimeError, match='search_provider_http_302'):
        transport.post_json('https://api.tavily.com/search', {}, {})
    assert operations == [('proxy', '127.0.0.1', 17891), ('tunnel', 'api.tavily.com', 443), ('POST', '/search')]


@pytest.mark.parametrize("port", [17890, 7890, 80])
def test_proxy_strict_and_public_no_proxy_scrub(port):
    with pytest.raises(PermissionError):
        enforce_proxy(f'http://127.0.0.1:{port}')
    env = download_environment(inherited={'NO_PROXY': 'pypi.org,kaggle.com,huggingface.co,github.com',
                                          'HTTPS_PROXY': f'http://127.0.0.1:{port}', 'HF_ENDPOINT': 'https://hf-mirror.com'})
    assert all(env[key] == DOWNLOAD_PROXY for key in ('HTTPS_PROXY', 'http_proxy', 'ALL_PROXY'))
    assert all(host not in env['NO_PROXY'] for host in ('pypi.org', 'kaggle.com', 'huggingface.co', 'github.com'))
    assert '127.0.0.1' in env['NO_PROXY'] and 'HF_ENDPOINT' not in env


@contextmanager
def local_sshd(directory):
    for name in ('client', 'host'):
        subprocess.run(['/usr/bin/ssh-keygen', '-q', '-N', '', '-t', 'ed25519', '-f', str(directory / name)], check=True)
    shutil.copyfile(directory / 'client.pub', directory / 'allowed')
    host_key = (directory / 'host.pub').read_text().split()
    with socket.socket() as reserve:
        reserve.bind(('127.0.0.1', 0))
        port = reserve.getsockname()[1]
    known_hosts = directory / 'known_hosts'
    known_hosts.write_text(f'[127.0.0.1]:{port} {host_key[0]} {host_key[1]}\n')
    config = directory / 'sshd.conf'
    config.write_text(f'Port {port}\nListenAddress 127.0.0.1\nHostKey {directory}/host\nPidFile {directory}/sshd.pid\n'
                      f'AuthorizedKeysFile {directory}/allowed\nStrictModes no\nAllowStreamLocalForwarding yes\n'
                      'PasswordAuthentication no\nUsePAM no\nLogLevel ERROR\n')
    ssh = ['/usr/bin/ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', f'UserKnownHostsFile={known_hosts}',
           '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=yes', '-p', str(port), '-i', str(directory / 'client'),
           getpass.getuser() + '@127.0.0.1']
    with subprocess.Popen(['/usr/sbin/sshd', '-D', '-e', '-f', str(config)], stderr=subprocess.DEVNULL) as child:
        try:
            for _ in range(50):
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=.1):
                        break
                except ConnectionRefusedError:
                    time.sleep(.02)
            else:
                pytest.fail('ephemeral loopback SSH daemon never accepted connections')
            yield ssh
        finally:
            child.terminate()
            child.wait(timeout=5)



@pytest.mark.skipif(not Path("/usr/sbin/sshd").is_file(), reason="requires local OpenSSH server")
def test_streamlocal_reverse_only_for_present_services(tmp_path):
    import tempfile
    from socketserver import BaseRequestHandler, ThreadingUnixStreamServer

    from integrations.gen2_thin.model_relay import serve

    class Reply(BaseRequestHandler):
        def handle(self):
            self.request.sendall(b"local gate")

    with tempfile.TemporaryDirectory(prefix="g2-ssh-", dir="/tmp") as directory:
        local = Path(directory)
        with local_sshd(tmp_path) as ssh, serve(ThreadingUnixStreamServer(str(local / "host.sock"), Reply)):
            with reverse_sockets(local, ssh) as (forwarded, alive):
                assert alive() and not (forwarded / "egress.sock").exists()
                with socket.socket(socket.AF_UNIX) as conn:
                    conn.connect(str(forwarded / "host.sock"))
                    assert conn.recv(80) == b"local gate"
            assert not forwarded.exists()
            empty = local / "empty"
            empty.mkdir()
            with reverse_sockets(empty, ssh) as (forwarded_empty, alive_empty):
                assert alive_empty() and forwarded_empty.is_dir() and not list(forwarded_empty.iterdir())
            assert not forwarded_empty.exists()


def test_reject_unfrozen_type_c_parity(tmp_path):
    binding = fixture_task(tmp_path, kind="type_c")
    with pytest.raises(ValueError, match="frozen deployment parity"):
        check_deployment_parity(binding)
    runtime = {"python": "3.11", "accelerator": "T4", "accelerator_count": 1,
               "submission_filename": "submission.csv", "memory_gib": 16, "disk_gib": 40, "wall_seconds": 3600}
    path = binding.root / "parity.json"
    rules = {**binding.task.type_c, "deployment_parity_receipt": path.name, "runtime": runtime}
    content = {**runtime, "competition": "contest", "internet": False, "verified": True,
               "kernel_ref": "fixture/parity", "kernel_version": 3, "first_batch_ok": True,
               "offline_wheels_verified": True, "sources": rules["approved_sources"],
               "peak_rss_gib": 5, "peak_disk_gib": 8, "estimated_full_seconds": 125,
               "working_output": "/kaggle/working/submission.csv"}
    write_object(path, content)
    binding = replace(binding, task=replace(binding.task, type_c=rules),
                      lock=replace(binding.lock, files=(*binding.lock.files, (path.name, digest(path)))))
    check_deployment_parity(binding)
    write_object(path, {**content, "internet": True})
    with pytest.raises(ValueError):
        check_deployment_parity(binding)


def test_type_c_t0_score_comes_from_the_frozen_ruler(tmp_path):
    binding = fixture_task(tmp_path, kind="type_c")
    task = binding.task
    options = {"validate_private": lambda p: p.relative_to(tmp_path), "local": tmp_path / "nvme"}
    with pytest.raises(ValueError, match="t0_baseline.dev_score"):
        replace(task, t0_dev_score=0.47887816617245205).binding(**options)

    doc = read_object(binding.lock.path, "test validation lock")
    current = 0.6917317562067563
    doc["t0_baseline"] = {"dev_score": current}
    write_object(binding.lock.path, doc)
    with pytest.raises(ValueError, match="differs from the validation lock T0"):
        replace(task, t0_dev_score=0.47887816617245205).binding(**options)
    assert task.binding(**options).t0_dev_score == current
    assert replace(task, t0_dev_score=current).binding(**options).t0_dev_score == current
