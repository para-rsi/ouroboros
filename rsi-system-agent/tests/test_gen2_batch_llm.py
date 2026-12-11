"""Offline coverage of the Host batch LLM contract and spend limits."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Event, Lock, Thread
import time
from unittest.mock import Mock

import pytest

from integrations.gen2_thin.batch_llm import BatchLLM, DEFAULT_BATCH_LLM, resolve_batch_llm
from integrations.gen2_thin.cli import main as rsi_main
from integrations.gen2_thin.executor import opening
from integrations.gen2_thin.model_relay import serve
from integrations.gen2_thin.service import Host, HostSocket
from scripts.gen2_run import build_parser, resolve_launch_controls

OPENING_ARGS = dict(rules="", deadline=1, has_tree=False, has_platform=False, artifact="candidate", entry="run.py")


@contextmanager
def _mock_completion(*, blocked=False):
    calls = []
    reached, release = Event(), Event()
    if not blocked:
        release.set()
    lock = Lock()
    active = peak = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal active, peak
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                calls.append((self.path, self.headers.get("Authorization"), payload))
                active += 1
                peak = max(peak, active)
            reached.set()
            try:
                assert release.wait(8)
                result = {"choices": [{"message": {"content": '{"label":"example"}'}}],
                          "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}}
                body = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            finally:
                with lock:
                    active -= 1

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield (f"http://127.0.0.1:{server.server_port}/v1/chat/completions", calls, reached, release,
                   lambda: peak)
        finally:
            release.set()
            server.shutdown()
            thread.join(timeout=3)


def _host(tmp_path, endpoint, *, live=True, research=False, enabled=True, **settings):
    run, private = tmp_path / "run", tmp_path / "private"
    work = run / "work"
    work.mkdir(parents=True)
    private.mkdir()
    config = resolve_batch_llm({"enabled": enabled, "endpoint_url": endpoint, **settings})
    batch = BatchLLM(run, work, config) if enabled else None
    assets, dr = Mock(), Mock()
    host = Host(run, private, None, None, assets, time.time() + 60, 1,
                live=live, is_research_line=research, batch_llm=batch, dr=dr)
    return host, work, assets, dr


def _write_input(work, count=2):
    (work / "in.jsonl").write_text("".join(json.dumps({"id": i, "prompt": f"label {i}"}) + "\n" for i in range(count)))


@pytest.mark.parametrize(("live", "research", "enabled"), [(True, False, False), (True, True, True), (False, False, True)])
def test_batch_llm_disabled_and_rule_zero_http_no_upstream(tmp_path, live, research, enabled):
    endpoint = DEFAULT_BATCH_LLM["endpoint_url"]
    host, work, assets, dr = _host(tmp_path, endpoint, live=live, research=research, enabled=enabled)
    for action in ("status", "run"):
        code, result = host.http_dispatch("POST", f"/batch_llm/{action}", {})
        assert (code, result["error_code"]) == (403, "batch_llm_disabled")
    if not live or research:
        assert host.http_dispatch("POST", "/v1/asset/request", {"asset_id": "public", "source": "https://example.com"})[0] == 403
        code, result = host.http_dispatch("POST", "/v1/dr/finish", {"job_id_or_url": "dr-1"})
        assert code == 403
        assets.request.assert_not_called()
        dr.finish.assert_not_called()
    assert "batch-llm" not in opening(**OPENING_ARGS)
    assert not (work.parent / "batch_llm_ledger.jsonl").exists()


def test_batch_llm_rpc_cli_atomic_jsonl_and_ledger(tmp_path, capsys):
    keyfile = tmp_path / "key"
    keyfile.write_text("example-test-key\n")
    with _mock_completion() as (endpoint, upstream, _, _, _):
        host, work, _, _ = _host(tmp_path, endpoint, api_key_file=str(keyfile))
        _write_input(work)
        (work / "outputs").mkdir()
        # The socket path is deliberately short enough for AF_UNIX on any pytest basetemp.
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="g2-batch-", dir="/tmp") as directory:
            socket_path = Path(directory) / "host.sock"
            with serve(HostSocket(socket_path, host)):
                argv = ["batch-llm", "run", "--input", "/work/in.jsonl", "--output", "outputs/out.jsonl",
                        "--system", "classify", "--max-tokens", "17", "--json-mode"]
                assert rsi_main(argv, sock_path=socket_path) == 0
                result = json.loads(capsys.readouterr().out)
        assert result["requests"] == 2 and result["tokens"] == 18
        assert result["cost_usd"] == pytest.approx(0.000045)
        assert [(row["id"], row["text"]) for row in map(json.loads, (work / "outputs/out.jsonl").read_text().splitlines())] == [
            (0, '{"label":"example"}'), (1, '{"label":"example"}'),
        ]
        assert len(upstream) == 2
        for target, auth, data in upstream:
            assert target == "/v1/chat/completions" and auth == "Bearer example-test-key"
            assert data["messages"][0] == {"role": "system", "content": "classify"}
            assert data["max_tokens"] == 17 and data["temperature"] == 0
            assert data["response_format"] == {"type": "json_object"}
        ledger = host.batch_llm.ledger
        events = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert [row["event"] for row in events] == ["reserved", "settled"]
        assert sum(row["tokens_delta"] for row in events) == 18
        assert "example-test-key" not in ledger.read_text() and "label 0" not in ledger.read_text()
        assert BatchLLM(work.parent, work, host.batch_llm.config).status()["tokens_used"] == 18
        assert "rsi batch-llm" in opening(**OPENING_ARGS, has_batch_llm=True)


@pytest.mark.parametrize(("field", "amount", "code"), [
    ("max_requests_per_run", 1, "requests"), ("max_tokens_per_run", 240, "tokens"), ("max_cost_usd", 0.0001, "cost"),
])
def test_batch_llm_three_budget_caps_prevent_any_upstream_request(tmp_path, field, amount, code):
    with _mock_completion() as (endpoint, upstream, _, _, _):
        host, work, _, _ = _host(tmp_path, endpoint, **{field: amount})
        _write_input(work)
        status, result = host.http_dispatch("POST", "/batch_llm/run",
                                            {"input": "in.jsonl", "output": "out.jsonl", "max_tokens": 12})
        assert (status, result["error_code"]) == (429, f"batch_llm_{code}_limit")
        assert not upstream
        assert not (work / "out.jsonl").exists() and not list(work.glob(".batch-llm-*"))


def test_batch_llm_reservations_and_upstream_concurrency_are_shared(tmp_path):
    with _mock_completion(blocked=True) as (endpoint, upstream, reached, release, peak):
        host, work, _, _ = _host(tmp_path, endpoint, max_requests_per_run=3, max_concurrency=1)
        _write_input(work)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(host.http_dispatch, "POST", "/batch_llm/run", {"input": "in.jsonl", "output": "one.jsonl"})
            try:
                assert reached.wait(5)
                assert host.batch_llm.status()["requests_used"] == 2
                status, reply = host.http_dispatch("POST", "/batch_llm/run", {"input": "in.jsonl", "output": "two.jsonl"})
                assert status == 429 and reply["error_code"] == "batch_llm_requests_limit"
                assert not (work / "one.jsonl").exists() and len(upstream) == 1
            finally:
                release.set()
            assert first.result(timeout=5)[0] == 200
        assert peak() == 1 and len(upstream) == 2


def test_batch_llm_rejects_traversal_and_workspace_symlinks(tmp_path):
    with _mock_completion() as (endpoint, upstream, _, _, _):
        host, work, _, _ = _host(tmp_path, endpoint)
        _write_input(work)
        secret_dir = tmp_path / "secret"
        secret_dir.mkdir()
        (secret_dir / "secret.txt").write_text("private")
        (work / "escape").symlink_to(secret_dir, target_is_directory=True)
        (work / "secret.jsonl").symlink_to(secret_dir / "secret.txt")
        for input_name, output_name in (("../secret/secret.txt", "out.jsonl"), ("secret.jsonl", "out.jsonl"),
                                        ("in.jsonl", "escape/secret.txt"), ("in.jsonl", "/tmp/out.jsonl")):
            code, result = host.http_dispatch("POST", "/batch_llm/run", {"input": input_name, "output": output_name})
            assert code == 400 and result["error_code"] in {"batch_llm_invalid_path", "batch_llm_workspace_error"}
        assert not upstream and (secret_dir / "secret.txt").read_text() == "private"


def test_route_b_cli_defaults_and_maxima_match_launch_policy():
    parser = build_parser()
    args = parser.parse_args(["--task", "kaggle", "--mode", "live"])
    default = resolve_launch_controls(args)
    assert default["network_research"]["l1_search"]["max_calls_per_run"] == 200
    assert default["network_research"]["l3_dr"]["max_per_run"] == 10
    assert args.alt_worker_max_calls == 10
    assert default["batch_llm"] == DEFAULT_BATCH_LLM

    flags = ["--l1-max-calls-per-run", "1000", "--alt-worker-max-calls", "30", "--dr-max-per-run", "50",
             "--dr-default-provider", "gemini", "--dr-allowed-providers", "gemini_dr,gemini_chat",
             "--no-dr-allow-follow-up", "--enable-batch-llm"]
    args = parser.parse_args(["--task", "kaggle", "--mode", "live", *flags])
    controls = resolve_launch_controls(args)
    dr = controls["network_research"]["l3_dr"]
    assert dr["max_per_run"] == 50 and dr["default_provider"] == "gemini_dr"
    assert dr["allowed_providers"] == ["gemini_dr", "gemini_chat"] and not dr["allow_follow_up"]
    assert controls["alt_worker"]["max_calls_per_run"] == 30
    assert controls["network_research"]["l1_search"]["max_calls_per_run"] == 1000
    assert controls["batch_llm"]["enabled"] is True
