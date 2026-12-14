"""Cluster probe and worker site selection checks."""
from io import BytesIO
import json
from types import SimpleNamespace

from gen2_harness.cluster_probe import COCKPIT
from gen2_harness.host_handoff import choose_worker_site, cockpit_probe


def test_cockpit_simple_machines_supplies_worker_site_selection(monkeypatch):
    a100 = dict(index=4, name='NVIDIA A100', memory_used_mb=12.0, memory_total_mb=81920.0)
    h100 = dict(index=2, name='NVIDIA H100', memory_used_mb=76200.0, memory_total_mb=81559.0)
    legacy = dict(index=3, model='NVIDIA A100', used_mib=25000, free_mib=50000)
    payload = {'machines': [
        dict(machine_id='local', name='GPU16', last_probe=dict(status='online', gpus=[a100])),
        dict(machine_id='gpu52', name='GPU52', last_probe=dict(status='online', gpus=[h100])),
        dict(machine_id='gpu03', name='GPU03', gpus=[legacy]),
        dict(machine_id='gpu81', name='GPU81', last_probe=dict(status='online', gpus=[])),
        dict(machine_id='unconfigured', name='other', gpus=[a100]),
    ]}

    def open_machines(url, *, timeout):
        assert url.endswith('/api/simple/machines') and timeout > 0
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr('gen2_harness.host_handoff.build_opener', lambda _: SimpleNamespace(open=open_machines))
    inventory = cockpit_probe(COCKPIT)
    assert set(inventory) == {'gpu16', 'gpu52', 'gpu03', 'gpu81'}
    assert inventory['gpu16'] == [dict(index=4, model='NVIDIA A100', used_mib=12, free_mib=81908, reserved=False)]
    assert inventory['gpu52'][0]['free_mib'] == 5359 and inventory['gpu03'] == [legacy]
    assert choose_worker_site(inventory, min_free_gib=16) == 'gpu16'
