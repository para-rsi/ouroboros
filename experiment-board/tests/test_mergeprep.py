import json
import os

from board import quota, summaries
from board.launcher.manager import _resolve_pool_routing_plan
from board.launcher.store import _input_fingerprint, _verify_input_fingerprints


def test_memory_source_metadata_and_contents(tmp_path):
    tree = tmp_path / "TREE.md"
    tree.write_text("first")
    file_fp = _input_fingerprint(tree)
    dir_fp = _input_fingerprint(tmp_path)
    assert _verify_input_fingerprints([file_fp, dir_fp]) is None
    ns = tree.stat().st_mtime_ns + 1000000
    os.utime(tree, ns=(ns, ns))
    assert _verify_input_fingerprints([file_fp])
    tree.write_text("other")
    assert _verify_input_fingerprints([dir_fp])


def test_ds1214_routes_and_frozen_darvin():
    values = dict(model="gpt-6.2-sol", subagent_enabled=True, subagent_model=quota.DS1214)
    plan, rows, errors = _resolve_pool_routing_plan(line="kaggle", resolved=values)
    assert not errors and plan["personal_reserve_credits"] == 8000
    assert [leg["upstream_model"] for leg in rows[-1]["legs"]] == [quota.DS1214, "phanrouter-deepseek-v4.1-flash-1017"]
    assert quota.normalize_reasoning_effort(quota.DS1214, "medium") == "low"
    assert quota.normalize_reasoning_effort("deepseek-v4.1-flash-1017", "medium") == "medium"
    for key in ("model", "subagent_model", "judge_preset"):
        _, _, errors = _resolve_pool_routing_plan(line="darvin", resolved={key: quota.DS1214})
        assert any("darvin_ds1214_unsupported" in e for e in errors)


def test_summary_limits(monkeypatch):
    class Capture:
        def open(self, req, timeout):
            assert timeout == 45
            self.body = json.loads(req.data)
            raise TimeoutError
    capture = Capture()
    monkeypatch.setattr(summaries.urllib.request, "build_opener", lambda *_: capture)
    for model, limit in (("qwen4-35b-a3b", 2048), (quota.DS1214, 8192)):
        summaries.default_chat_transport("http://localhost", "", model, "", "", reasoning_effort="none")
        assert capture.body["max_tokens"] == limit
    assert capture.body["reasoning_effort"] == "low"
