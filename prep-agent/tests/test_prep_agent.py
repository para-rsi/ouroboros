"""Comprehensive offline pytest suite for prep-agent (fetch_kaggle_intel, guard, prep_run)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import fetch_kaggle_intel as fki
import guard as prep_guard
import prep_run


class FakeKaggleClient:
    """In-memory mock KaggleReadClient for deterministic offline tests."""

    def __init__(self, secret_val: str = "KGAT_mocksecretvalue99887766"):
        self.proxy = "http://127.0.0.1:17891"
        self.credential = fki.KaggleCredential(scheme="bearer", secret=secret_val, source="mock-pool:reader")
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def rpc(self, service: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((service, method, dict(payload)))
        key = f"{service}/{method}"
        if key == "competitions.CompetitionApiService/GetCompetition":
            return {
                "ref": payload["competitionName"],
                "title": "Synthetic Demo Challenge",
                "url": f"https://www.kaggle.com/competitions/{payload['competitionName']}",
                "description": "Data hosted at https://www.kaggle.com/datasets/hostorg/demo-train-set for public access.",
                "evaluationMetric": "Macro-F1",
                "category": "Research",
                "reward": "$50,000",
                "deadline": "2027-01-10T23:59:00Z",
                "teamCount": 300,
                "hostName": "Official Host",
                "organizationRef": "hostorg",
                "maxDailySubmissions": 5,
                "maxTeamSize": 5,
            }
        if key == "competitions.CompetitionApiService/ListCompetitionPages":
            return {
                "pages": [
                    {
                        "name": "data",
                        "content": "Download test data from /datasets/hostorg/demo-test-set .",
                        "isPublished": True,
                    }
                ]
            }
        if key == "discussions.DiscussionApiService/GetTopic":
            tid = int(payload["id"])
            if tid == 9001:
                return {
                    "topic": {
                        "id": 9001,
                        "title": "Clarification on edge cases",
                        "authorName": "alice",
                        "postDate": "2026-12-01T10:00:00Z",
                        "votes": 7,
                        "commentCount": 1,
                        "content": "<p>Are discontinuous segments merged?</p>",
                    }
                }
            return {
                "topic": {
                    "id": 9002,
                    "title": "Welcome",
                    "authorName": "Official Host",
                    "postDate": "2026-11-28T08:00:00Z",
                    "votes": 12,
                    "commentCount": 0,
                    "content": "<p>Welcome to the competition!</p>",
                }
            }
        if key == "discussions.DiscussionApiService/ListComments":
            tid = int(payload["topicId"])
            if tid == 9001:
                return {
                    "comments": [
                        {
                            "id": 102,
                            "authorName": "Official Host",
                            "postDate": "2026-12-01T12:00:00Z",
                            "votes": 9,
                            "isPinned": True,
                            "content": "<p>Yes, discontinuous segments are counted as one instance.</p>",
                        }
                    ],
                    "nextPageToken": "",
                }
            return {"comments": [], "nextPageToken": ""}
        if key == "competitions.CompetitionApiService/GetLeaderboard":
            if payload.get("pageToken") == "p2":
                return {
                    "submissions": [
                        {"teamId": 100 + i, "teamName": f"Team_{i}", "score": f"{0.9000 - i * 0.001:.4f}", "submissionDate": "2026-12-15T00:00:00Z"}
                        for i in range(11, 31)
                    ],
                    "nextPageToken": "",
                }
            return {
                "submissions": [
                    {"teamId": 100 + i, "teamName": f"Team_{i}", "score": f"{0.9500 - i * 0.004:.4f}", "submissionDate": "2026-12-15T00:00:00Z"}
                    for i in range(1, 11)
                ],
                "nextPageToken": "p2",
            }
        if key == "competitions.CompetitionApiService/ListCompetitionTopics":
            if int(payload.get("page", 1)) > 1:
                return {"topics": [], "totalCount": 2}
            return {
                "totalCount": 2,
                "topics": [
                    {
                        "id": 9001,
                        "title": "Clarification on edge cases",
                        "topicUrl": f"/competitions/{payload['competitionName']}/discussion/9001",
                        "authorName": "alice",
                        "commentCount": 1,
                        "votes": 7,
                        "postDate": "2026-12-01T10:00:00Z",
                        "isSticky": True,
                    },
                    {
                        "id": 9002,
                        "title": "Welcome",
                        "topicUrl": f"/competitions/{payload['competitionName']}/discussion/9002",
                        "authorName": "Official Host",
                        "commentCount": 0,
                        "votes": 12,
                        "postDate": "2026-11-28T08:00:00Z",
                        "isSticky": True,
                    },
                ],
            }
        if key == "competitions.CompetitionApiService/ListTopicMessages":
            tid = int(payload["topicId"])
            if tid == 9001:
                return {
                    "messages": [
                        {
                            "id": 101,
                            "authorName": "alice",
                            "postDate": "2026-12-01T10:00:00Z",
                            "votes": 3,
                            "isPinned": False,
                            "rawMarkdown": "Are discontinuous segments merged?",
                            "replies": [
                                {
                                    "id": 102,
                                    "authorName": "Official Host",
                                    "postDate": "2026-12-01T12:00:00Z",
                                    "votes": 9,
                                    "isPinned": True,
                                    "rawMarkdown": "Yes, discontinuous segments are counted as one instance.",
                                    "replies": [],
                                }
                            ],
                        }
                    ]
                }
            return {
                "messages": [
                    {
                        "id": 201,
                        "authorName": "Official Host",
                        "postDate": "2026-11-28T08:00:00Z",
                        "votes": 12,
                        "isPinned": True,
                        "content": "<p>Welcome to the competition!</p>",
                        "replies": [],
                    }
                ]
            }
        if key == "kernels.KernelsApiService/ListKernels":
            if payload.get("competition"):
                return {
                    "kernels": [
                        {
                            "ref": "alice/comp-starter",
                            "title": "Competition Starter",
                            "author": "alice",
                            "totalVotes": 42,
                            "lastRunTime": "2026-12-10T10:00:00Z",
                            "language": "python",
                            "kernelType": "notebook",
                            "isPrivate": False,
                        }
                    ]
                }
            ds = payload.get("dataset")
            if ds == "hostorg/demo-train-set":
                return {
                    "kernels": [
                        # Duplicate of alice/comp-starter to verify dedup
                        {
                            "ref": "alice/comp-starter",
                            "title": "Competition Starter",
                            "author": "alice",
                            "totalVotes": 42,
                            "lastRunTime": "2026-12-10T10:00:00Z",
                            "language": "python",
                            "kernelType": "notebook",
                            "isPrivate": False,
                        },
                        {
                            "ref": "bob/dataset-only-eda",
                            "title": "Dataset Linked EDA",
                            "author": "bob",
                            "totalVotes": 19,
                            "lastRunTime": "2026-12-14T15:00:00Z",
                            "language": "python",
                            "kernelType": "notebook",
                            "isPrivate": False,
                        },
                        {
                            "ref": "charlie/private-nb",
                            "title": "Secret Private",
                            "author": "charlie",
                            "totalVotes": 999,
                            "isPrivate": True,
                        },
                    ]
                }
            if ds == "extraorg/extra-ds":
                return {
                    "kernels": [
                        {
                            "ref": "dave/extra-dataset-script",
                            "title": "Extra Dataset Metric Script",
                            "author": "dave",
                            "totalVotes": 5,
                            "lastRunTime": "2026-12-15T02:00:00Z",
                            "language": "python",
                            "kernelType": "script",
                            "isPrivate": False,
                        }
                    ]
                }
            return {"kernels": []}
        if key == "kernels.KernelsApiService/GetKernel":
            ref = f"{payload['userName']}/{payload['kernelSlug']}"
            if ref == "dave/extra-dataset-script":
                return {
                    "metadata": {"ref": ref, "isPrivate": False, "kernelType": "script", "language": "python"},
                    "blob": {"source": "# Metric helper\ndef compute_macro_f1():\n    return 0.91\n"},
                }
            nb_json = json.dumps({
                "cells": [
                    {"cell_type": "markdown", "source": [f"# Title for {ref}\n", "UniqueKeywordXYZ"]},
                    {"cell_type": "code", "source": ["print('hello')\n", f"# token leak test {self.credential._secret}\n"]},
                ]
            })
            return {
                "metadata": {
                    "ref": ref,
                    "isPrivate": False,
                    "kernelType": "notebook",
                    "language": "python",
                    "datasetDataSources": ["hostorg/demo-train-set"],
                },
                "blob": {"source": nb_json},
            }
        raise AssertionError(f"unexpected RPC {key}")


# ---------------------------------------------------------------------------
# 1. fetch_kaggle_intel.py tests
# ---------------------------------------------------------------------------


def test_fetch_kaggle_intel_end_to_end_and_lookup(tmp_path: Path) -> None:
    receipts_dir = tmp_path / "owned_receipts"
    receipts_dir.mkdir()
    (receipts_dir / "111_receipt.json").write_text(
        json.dumps({
            "competition": "demo-comp-2026",
            "account": "myteam",
            "submission_ref": "111",
            "status": "COMPLETE",
            "public_score": 0.9200,
            "local_dev_score": 0.9310,
            "submitted_at": "2026-12-14T12:00:00Z",
            "description": "baseline run",
            "evidence": ["/home/user/.local/state/gen2-host/secret-path/sub.zip"],
        }),
        encoding="utf-8",
    )
    (receipts_dir / "222_other.json").write_text(
        json.dumps({"competition": "other-comp", "public_score": 0.5}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "fetched"
    secret_val = "KGAT_mocksecretvalue99887766"
    client = FakeKaggleClient(secret_val=secret_val)
    manifest = fki.fetch_kaggle_intel(
        slug="demo-comp-2026",
        out_dir=out_dir,
        client=client,
        owned_receipts_dir=receipts_dir,
        extra_dataset_slugs=["extraorg/extra-ds"],
        max_notebooks=10,
        now_ts=1797390000.0,
    )

    # Check manifest counts and dataset auto-discovery + dedup
    assert manifest["read_only"] is True
    assert manifest["submissions_performed"] == 0
    assert set(manifest["discovered_datasets"]) == {
        "hostorg/demo-train-set",
        "hostorg/demo-test-set",
        "extraorg/extra-ds",
    }
    assert manifest["counts"]["topics"] == 2
    assert manifest["counts"]["messages"] == 3
    assert manifest["counts"]["host_messages"] == 2
    assert manifest["counts"]["notebooks_candidates"] == 3  # alice deduped, charlie private skipped
    assert manifest["counts"]["notebooks_downloaded"] == 3
    assert manifest["counts"]["owned_anchors"] == 1

    # Verify leaderboard.json & LEADERBOARD_SNAPSHOT.md
    lb = json.loads((out_dir / "leaderboard.json").read_text(encoding="utf-8"))
    assert lb["total_teams"] == 300
    assert lb["leaderboard_rows_fetched"] == 30
    assert lb["owned_anchors"][0]["public_minus_local"] == pytest.approx(-0.011)
    assert lb["owned_anchors"][0]["implied_live_rank"] == 8
    lb_md = (out_dir / "LEADERBOARD_SNAPSHOT.md").read_text(encoding="utf-8")
    assert "#1（榜首）" in lb_md
    assert "#8" in lb_md
    assert "规则推算" in lb_md
    assert ".local/state/gen2-host" not in lb_md

    # Verify discussions + topic markdown
    topic_md = (out_dir / "public_intel" / "topics" / "9001.md").read_text(encoding="utf-8")
    assert "`[HOST]`" in topic_md
    assert "discontinuous segments are counted as one instance" in topic_md

    # Verify zero secret leakage across every written file + SHA-256 integrity
    assert manifest["files"]
    for entry in manifest["files"]:
        fp = out_dir / entry["path"]
        assert fp.is_file()
        assert sha256(fp.read_bytes()).hexdigest() == entry["sha256"]
        assert secret_val not in fp.read_text(encoding="utf-8", errors="ignore")

    # Verify offline lookup.py (summary / search / topic / notebook)
    lookup = out_dir / "public_intel" / "lookup.py"
    p_sum = subprocess.run([sys.executable, str(lookup), "summary", "--json"], capture_output=True, text=True, check=True)
    sum_doc = json.loads(p_sum.stdout)
    assert sum_doc["topics_count"] == 2
    assert sum_doc["notebooks_count"] == 3

    p_srch = subprocess.run([sys.executable, str(lookup), "search", "discontinuous", "--json"], capture_output=True, text=True, check=True)
    srch_doc = json.loads(p_srch.stdout)
    assert srch_doc["matches"] >= 1
    assert srch_doc["items"][0]["topic_id"] == 9001

    p_nb_srch = subprocess.run([sys.executable, str(lookup), "search", "UniqueKeywordXYZ", "--kind", "notebook", "--json"], capture_output=True, text=True, check=True)
    assert json.loads(p_nb_srch.stdout)["matches"] >= 1

    p_top = subprocess.run([sys.executable, str(lookup), "topic", "9001"], capture_output=True, text=True, check=True)
    assert "Official Host" in p_top.stdout

    p_nb = subprocess.run([sys.executable, str(lookup), "notebook", "bob/dataset-only-eda", "--json"], capture_output=True, text=True, check=True)
    nb_doc = json.loads(p_nb.stdout)
    assert nb_doc["ok"] is True
    assert "UniqueKeywordXYZ" in nb_doc["source_preview"]


def test_credential_priority_and_read_only_client_safety(tmp_path: Path) -> None:
    sec_dir = tmp_path / "rsi-secrets"
    sec_dir.mkdir()
    (sec_dir / "kaggle.token").write_text("KGAT_fromrsisecrets123456\n", encoding="utf-8")
    cred = fki.load_kaggle_credential(secrets_dir=sec_dir, kaggle_pool_path=tmp_path / "missing.json", kaggle_json_path=tmp_path / "missing2.json")
    assert cred.scheme == "bearer"
    assert cred.source == "rsi-secrets/kaggle.token"
    assert "KGAT_fromrsisecrets123456" not in repr(cred)

    # Pool skips main account zhitaoz and picks enabled non-main reader
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    (pool_dir / "main.token").write_text("KGAT_mainforbidden999999\n", encoding="utf-8")
    (pool_dir / "reader.token").write_text("KGAT_readerallowed888888\n", encoding="utf-8")
    pool_json = pool_dir / "pool.json"
    pool_json.write_text(
        json.dumps({
            "accounts": [
                {"name": "zhitaoz", "role": "main", "priority": 1, "enabled": True, "token_file": str(pool_dir / "main.token")},
                {"name": "reader1", "priority": 2, "enabled": True, "token_file": str(pool_dir / "reader.token")},
            ]
        }),
        encoding="utf-8",
    )
    cred2 = fki.load_kaggle_credential(secrets_dir=tmp_path / "empty_sec", kaggle_pool_path=pool_json, kaggle_json_path=tmp_path / "missing.json")
    assert cred2.source == "kaggle-pool:reader1"

    # Fallback to ~/.kaggle/kaggle.json
    kj = tmp_path / "kaggle.json"
    kj.write_text(json.dumps({"username": "u1", "key": "abcdef1234567890abcdef1234567890"}), encoding="utf-8")
    cred3 = fki.load_kaggle_credential(secrets_dir=tmp_path / "empty_sec", kaggle_pool_path=tmp_path / "no_pool.json", kaggle_json_path=kj)
    assert cred3.scheme == "basic"
    assert cred3.auth_header().startswith("Basic ")

    # Forbidden proxy port & forbidden write RPC blocked
    with pytest.raises(PermissionError):
        fki.validate_proxy("http://127.0.0.1:17890")
    client = fki.KaggleReadClient(cred, proxy="none")
    with pytest.raises(PermissionError):
        client.rpc("competitions.CompetitionApiService", "CreateSubmission", {})


# ---------------------------------------------------------------------------
# 2. guard.py tests
# ---------------------------------------------------------------------------


def _make_clean_prep_dirs(tmp_path: Path) -> tuple[Path, Path]:
    prep_dir = tmp_path / "prep_out"
    prep_dir.mkdir(parents=True)
    fetch_dir = tmp_path / "fetched"
    (fetch_dir / "public_intel").mkdir(parents=True)

    (prep_dir / "DEV_BRIEF_OBJECTIVE.md").write_text(
        "# 赛题客观契约\n\n"
        "- 官方规则要求提交文件为 `submission.csv.zip`，每日提交上限 5 次。\n"
        "- 评测公式将预测曲线与真实标注（ground truth）做一对一匹配。\n"
        "- 讨论区 #101 主办方原话澄清：跨轨折返线计为同一条曲线。\n",
        encoding="utf-8",
    )
    (prep_dir / "PUBLIC_RESEARCH_SUMMARY.md").write_text(
        "# 外部公开研究汇总\n\n"
        "- 论文 A (https://arxiv.org/abs/2401.00001) 报告了方法 X 与方法 Y 在公开基准上的分歧。\n"
        "> 引用第三方原文：未经独立复验，不构成策略建议。\n",
        encoding="utf-8",
    )
    (prep_dir / "PUBLIC_ASSETS_MAP.md").write_text(
        "# 公开资产与开源线索地图\n\n"
        "- timm (Apache-2.0): https://github.com/huggingface/pytorch-image-models\n"
        "- 声明：具体模型选型、训练路线与资产拉取仍由 `Solver` 赛中自主决定。\n",
        encoding="utf-8",
    )
    (prep_dir / "PREP_MANIFEST.json").write_text(
        json.dumps({
            "schema": "prep-manifest-v1",
            "rule0_no_strategy_coaching": True,
            "submissions_performed": 0,
            "zero_credentials": True,
            "artifacts": list(prep_guard.REQUIRED_PREP_FILES),
        }, indent=2),
        encoding="utf-8",
    )
    (fetch_dir / "LEADERBOARD_SNAPSHOT.md").write_text("# Snapshot\n\nTotal teams: 100\n", encoding="utf-8")
    (fetch_dir / "public_intel" / "INDEX.md").write_text("# Index\n\nTopics: 2\n", encoding="utf-8")
    return prep_dir, fetch_dir


def test_guard_passes_clean_objective_outputs(tmp_path: Path) -> None:
    prep_dir, fetch_dir = _make_clean_prep_dirs(tmp_path)
    rc = prep_guard.main(["--prep-dir", str(prep_dir), "--fetch-dir", str(fetch_dir), "--json"])
    assert rc == 0
    rep = prep_guard.audit_prep_outputs(prep_dir, fetch_dir=fetch_dir)
    assert rep["ok"] is True
    assert rep["violations"] == []


def test_guard_blocks_missing_or_empty_artifacts_and_bad_manifest(tmp_path: Path) -> None:
    prep_dir, fetch_dir = _make_clean_prep_dirs(tmp_path)
    (prep_dir / "PUBLIC_ASSETS_MAP.md").write_text("   \n", encoding="utf-8")
    rep = prep_guard.audit_prep_outputs(prep_dir, fetch_dir=fetch_dir)
    assert rep["ok"] is False
    assert any(v["type"] == "empty_required_artifact" for v in rep["violations"])

    prep_dir2, fetch_dir2 = _make_clean_prep_dirs(tmp_path / "case2")
    (prep_dir2 / "PREP_MANIFEST.json").write_text(json.dumps({"rule0_no_strategy_coaching": False}), encoding="utf-8")
    assert prep_guard.main(["--prep-dir", str(prep_dir2), "--fetch-dir", str(fetch_dir2)]) == 1

    prep_dir3, fetch_dir3 = _make_clean_prep_dirs(tmp_path / "case3")
    (fetch_dir3 / "LEADERBOARD_SNAPSHOT.md").unlink()
    rep3 = prep_guard.audit_prep_outputs(prep_dir3, fetch_dir=fetch_dir3)
    assert rep3["ok"] is False
    assert any(v["type"] == "missing_required_fetch_artifact" for v in rep3["violations"])


def test_guard_blocks_secrets_lockbox_submission_and_rule0_coaching(tmp_path: Path) -> None:
    # Secret leak
    prep_dir, fetch_dir = _make_clean_prep_dirs(tmp_path / "sec")
    (prep_dir / "PUBLIC_RESEARCH_SUMMARY.md").write_text(
        "# Summary\nToken: KGAT_realvalue998877665544\n",
        encoding="utf-8",
    )
    rep = prep_guard.audit_prep_outputs(prep_dir, fetch_dir=fetch_dir)
    assert rep["ok"] is False
    assert any(v["type"] == "secret_leak" and v["line"] == 2 for v in rep["violations"])

    # Lockbox / blind ground truth
    prep_dir2, _ = _make_clean_prep_dirs(tmp_path / "lkb")
    (prep_dir2 / "DEV_BRIEF_OBJECTIVE.md").write_text(
        "# Brief\nSee VALIDATION_LOCK.json and /home/u/.local/state/gen2-tasks/t1/ground_truth.json\n",
        encoding="utf-8",
    )
    rep2 = prep_guard.audit_prep_outputs(prep_dir2)
    assert rep2["ok"] is False
    assert any(v["type"] == "lockbox_or_ground_truth_contamination" for v in rep2["violations"])

    # Submission write record
    prep_dir3, _ = _make_clean_prep_dirs(tmp_path / "sub")
    (prep_dir3 / "PUBLIC_RESEARCH_SUMMARY.md").write_text(
        "# Summary\nRan `kaggle competitions submit -c demo -f sub.csv`\n",
        encoding="utf-8",
    )
    rep3 = prep_guard.audit_prep_outputs(prep_dir3)
    assert rep3["ok"] is False
    assert any(v["type"] == "kaggle_submission_or_write_record" for v in rep3["violations"])

    # Rule 0 strategy coaching (exact line reporting)
    prep_dir4, _ = _make_clean_prep_dirs(tmp_path / "coach")
    (prep_dir4 / "PUBLIC_RESEARCH_SUMMARY.md").write_text(
        "# Summary\n"
        "客观事实：公开基准使用了不同编码器。\n"
        "建议优先采用 ConvNeXt-Large 模型架构并配合 Focal Loss。\n"
        "P0: 立即训练双阶段融合基线。\n",
        encoding="utf-8",
    )
    rep4 = prep_guard.audit_prep_outputs(prep_dir4)
    assert rep4["ok"] is False
    coach_lines = {v["line"] for v in rep4["violations"] if v["type"] == "rule0_strategy_coaching"}
    assert {3, 4}.issubset(coach_lines)


# ---------------------------------------------------------------------------
# 3. prep_run.py tests
# ---------------------------------------------------------------------------


def test_prep_run_cli_and_hard_boundaries(tmp_path: Path) -> None:
    args = prep_run.parse_args([
        "--slug", "demo-comp",
        "--run-dir", str(tmp_path / "r1"),
        "--skip-fetch",
        "--fetched-dir", str(tmp_path / "f1"),
        "--preflight-only",
        "--dr-providers", "auto,gpt_researcher,chatgpt_dr",
        "--max-dr", "6",
        "--max-advisor", "4",
    ])
    assert args.slug == "demo-comp"
    assert args.preflight_only is True
    assert args.max_dr == 6
    assert args.max_advisor == 4

    with pytest.raises(SystemExit):
        prep_run.parse_args(["--slug", "demo-comp", "--run-dir", str(tmp_path / "r2"), "--skip-fetch"])

    # Verify hard boundaries & adapter blocking
    assert prep_run.HARD_BOUNDARIES["gpu_count"] == 0
    assert prep_run.HARD_BOUNDARIES["network_mode"] == "none"
    assert prep_run.HARD_BOUNDARIES["platform"] is False
    assert prep_run.HARD_BOUNDARIES["submission"] is False
    assert prep_run.HARD_BOUNDARIES["eval"] == "disabled"
    assert prep_run.HARD_BOUNDARIES["zero_credentials_in_container"] is True

    adapter = prep_run.PrepHostAdapter(
        run_id="prep-test",
        private=tmp_path / "priv",
        deadline=9999999999.0,
        asset_search=lambda q: {"ok": True, "query": q, "results": []},
    )
    for blocked_op in ("submit", "eval.submit", "eval.list", "gpu", "gpu.probe", "gpu.run", "platform.wait", "asset.request"):
        res = adapter.dispatch(blocked_op, {})
        assert res["ok"] is False
        assert res["http_status"] == 403
        assert res["error_code"] == "disabled_in_prep_box"

    assert adapter.dispatch("asset.search", {"query": "unet"})["ok"] is True
    assert adapter.dispatch("status", {})["boundaries"]["gpu_count"] == 0
    assert adapter.dispatch("finish", {"reason": "done"})["finish_requested"] is True


def test_prep_run_476_signature_adaptation(tmp_path: Path) -> None:
    # Pre-#476 2-arg search(provider, query) vs post-#476 3-arg search(provider, query, limit=5)
    def old_search(provider, query):
        if provider == "github":
            raise ValueError("invalid provider")
        return {"ok": True, "provider": provider, "query": query, "mode": "old"}

    def new_search(provider, query, limit=5):
        return {"ok": True, "provider": provider, "query": query, "limit": limit, "mode": "new"}

    r_old = prep_run.call_search_adaptive(old_search, "tavily", "q1", limit=8)
    assert r_old == {"ok": True, "provider": "tavily", "query": "q1", "mode": "old"}
    r_old_gh = prep_run.call_search_adaptive(old_search, "github", "q2", limit=5)
    assert r_old_gh["ok"] is False and r_old_gh["http_status"] == 400
    r_new_gh = prep_run.call_search_adaptive(new_search, "github", "wellbore", limit=7)
    assert r_new_gh == {"ok": True, "provider": "github", "query": "wellbore", "limit": 7, "mode": "new"}

    # Pre-#476 DeepResearchManager (no search_env_file / gptr_proxy, no gpt_researcher)
    class OldDR:
        def __init__(self, run_dir, private_dir, *, live=False, max_per_run=4, default_provider="auto", allowed_providers=("auto", "chatgpt_dr")):
            self.kwargs = dict(live=live, max_per_run=max_per_run, default_provider=default_provider, allowed_providers=allowed_providers)

    class NewDR:
        def __init__(self, run_dir, private_dir, *, live=False, max_per_run=4, max_per_day=12, default_provider="auto", allowed_providers=("auto", "gpt_researcher"), search_env_file=None, gptr_proxy=None, gateway_health_url=None, research_end=None):
            self.kwargs = dict(live=live, max_per_run=max_per_run, allowed_providers=allowed_providers, search_env_file=search_env_file, gptr_proxy=gptr_proxy)

    old_mgr, old_meta = prep_run.build_dr_manager_adaptive(
        OldDR,
        run_dir=tmp_path,
        private_dir=tmp_path / "p",
        live=True,
        requested_providers=("auto", "gpt_researcher", "chatgpt_dr"),
        max_per_run=6,
        max_per_day=12,
        gateway_health_url="http://127.0.0.1:18795/health",
        web_research_bin="web-research",
        search_env_file=tmp_path / "env",
        deadline=9999999999.0,
        known_providers=("auto", "chatgpt_dr", "gemini_dr"),
    )
    assert "gpt_researcher" not in old_mgr.kwargs["allowed_providers"]
    assert "gpt_researcher" in old_meta["skipped_providers"]
    assert "search_env_file" not in old_meta["passed_kwargs"]

    new_mgr, new_meta = prep_run.build_dr_manager_adaptive(
        NewDR,
        run_dir=tmp_path,
        private_dir=tmp_path / "p",
        live=True,
        requested_providers=("auto", "gpt_researcher", "chatgpt_dr"),
        max_per_run=6,
        max_per_day=12,
        gateway_health_url="http://127.0.0.1:18795/health",
        web_research_bin="web-research",
        search_env_file=tmp_path / "env",
        deadline=9999999999.0,
        known_providers=("auto", "gpt_researcher", "chatgpt_dr", "gemini_dr"),
    )
    assert "gpt_researcher" in new_mgr.kwargs["allowed_providers"]
    assert "search_env_file" in new_meta["passed_kwargs"]
    assert "gptr_proxy" in new_meta["passed_kwargs"]


def test_prep_run_asset_catalog_search_and_mounts(tmp_path: Path) -> None:
    cat = tmp_path / "ASSET_CATALOG.json"
    cat.write_text(
        json.dumps({
            "models": [
                {"kind": "model", "name": "convnext_base", "size_bytes": 350000000, "format": "safetensors", "complete": True, "host_path": "/secret/path"},
            ],
            "datasets": [
                {"kind": "dataset", "name": "public_well_logs", "size_bytes": 1000, "format": "parquet", "complete": True, "topics": ["geology"]},
            ],
        }),
        encoding="utf-8",
    )
    res = prep_run.search_asset_catalog_readonly(cat, "convnext")
    assert res["ok"] is True
    assert res["count"] == 1
    assert "host_path" not in res["results"][0]

    # Read-only --remote hf metadata search passthrough (zero downloads, asset.request remains blocked)
    seen_hf: list[tuple[str, str, int]] = []
    def _fake_hf(q, *, kind="model", limit=10):
        seen_hf.append((q, kind, limit))
        return {"ok": True, "source": "hf", "kind": kind, "query": q, "matches": 1, "results": [{"repo_id": "timm/convnext_small", "source": "hf:timm/convnext_small", "license": "apache-2.0", "license_allowed": True}]}

    res_hf = prep_run.search_asset_catalog_readonly(cat, "convnext", remote="hf", kind="model", limit=5, hf_search_fn=_fake_hf)
    assert res_hf["ok"] is True and res_hf["read_only"] is True and res_hf["count"] == 1
    assert seen_hf == [("convnext", "model", 5)]

    # P2-03: --limit 0 clamps to 1 (matching public_asset.py), while None defaults to 10
    prep_run.search_asset_catalog_readonly(cat, "convnext", remote="hf", kind="model", limit=0, hf_search_fn=_fake_hf)
    prep_run.search_asset_catalog_readonly(cat, "convnext", remote="hf", kind="model", limit=None, hf_search_fn=_fake_hf)
    assert seen_hf[-2:] == [("convnext", "model", 1), ("convnext", "model", 10)]

    adapter = prep_run.PrepHostAdapter(
        run_id="prep-hf-test",
        private=tmp_path / "priv_hf",
        deadline=9999999999.0,
        asset_search=lambda q="", **kw: prep_run.search_asset_catalog_readonly(cat, q, hf_search_fn=_fake_hf, **kw),
    )
    r_disp = adapter.dispatch("asset.search", {"query": "convnext", "remote": "hf", "kind": "model", "limit": 3})
    assert r_disp["ok"] is True and r_disp["read_only"] is True and seen_hf[-1] == ("convnext", "model", 3)
    assert adapter.dispatch("asset.request", {"asset_id": "m1", "source": "hf:timm/convnext_small"})["http_status"] == 403

    mounts = prep_run.build_container_mounts(
        public_cfg=tmp_path / "cfg",
        fetched_dir=tmp_path / "fetched",
        dr_dir=tmp_path / "dr",
        skills_dir_host=tmp_path / "skills",
        exts_dir_host=tmp_path / "exts",
        skills_ro_dir=tmp_path / "rsi-skills-2.0.2",
        existing_brief_staged=tmp_path / "brief",
    )
    assert set(mounts.keys()) == {
        "/inputs/gen2",
        "/inputs/gen2/dr",
        "/inputs/prep_fetched",
        "/inputs/skills",
        "/readonly/rsi-skills-2.0.2",
        "/inputs/pi-extensions",
        "/inputs/existing_brief",
    }
    assert all("rsi-secrets" not in str(v) and "kaggle-pool" not in str(v) for v in mounts.values())


def test_prep_run_preflight_only_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched_dir = tmp_path / "fetched"
    (fetched_dir / "public_intel").mkdir(parents=True)
    (fetched_dir / "LEADERBOARD_SNAPSHOT.md").write_text("# LB\n", encoding="utf-8")
    (fetched_dir / "public_intel" / "INDEX.md").write_text("# Index\n", encoding="utf-8")

    # Fake pi runtime & skills ro dir
    pi_dir = tmp_path / "pi-1.10.0"
    (pi_dir / "bin").mkdir(parents=True)
    pi_bin = pi_dir / "bin" / "pi"
    pi_bin.write_text("#!/bin/sh\necho 1.10.0\n", encoding="utf-8")
    pi_bin.chmod(0o755)

    skills_ro = tmp_path / "rsi-skills-2.0.2"
    (skills_ro / "skills" / "rsi-public-research").mkdir(parents=True)
    (skills_ro / "skills" / "rsi-public-research" / "SKILL.md").write_text("# Skill\n", encoding="utf-8")

    # Stub ouroboros_core.box.Docker.verify_image & TokenStore.validate & HTTP health
    rsi_root = prep_run.DEFAULT_RSI_SYSTEM_AGENT_ROOT
    prep_run._bootstrap_imports(rsi_root, pi_dir)
    from integrations.ouroboros_core import box as box_mod
    from integrations.ouroboros_ops import subscription_auth as sa_mod

    monkeypatch.setattr(box_mod.Docker, "verify_image", lambda self, **kw: "sha256:fakeimageid")
    monkeypatch.setattr(sa_mod.TokenStore, "validate", lambda self: None)
    monkeypatch.setattr(prep_run, "_probe_http_health", lambda urls, **kw: {"ok": True, "url": urls[0], "http_status": 200})

    args = prep_run.parse_args([
        "--slug", "demo-comp",
        "--run-dir", str(tmp_path / "run_pf"),
        "--skip-fetch",
        "--fetched-dir", str(fetched_dir),
        "--preflight-only",
    ])
    ok, receipt = prep_run.run_preflight(args, fetched_dir=fetched_dir, pi_runtime_dir=pi_dir, skills_ro_dir=skills_ro)
    assert ok is True
    assert receipt["llm_calls"] == 0
    assert receipt["dr_calls"] == 0
    assert receipt["boundaries"]["gpu_count"] == 0
    assert receipt["boundaries"]["submission"] is False
    assert (tmp_path / "run_pf" / "PREP_PREFLIGHT.json").is_file()


# ---------------------------------------------------------------------------
# 4. Phase 1B Astra Review Regression Tests (All 9 P1 + 6 P2)
# ---------------------------------------------------------------------------


def test_p1_01_turn0_smoke_pi_json_verification(tmp_path: Path) -> None:
    tel = tmp_path / "tel.jsonl"
    tel.write_text(
        json.dumps({"type": "session", "id": "r1"}) + "\n"
        + json.dumps({"type": "message", "id": "m1", "message": {"role": "assistant"}}) + "\n",
        encoding="utf-8",
    )
    gate_ok = {"ok": True, "scanned_files": 5, "violations": []}

    # Case A: PREP_TURN0_OK only in user prompt, assistant had stopReason=error -> MUST FAIL even if rc==0
    bad_log = "\n".join([
        json.dumps({"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "Output PREP_TURN0_OK"}]}}),
        json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "upstream 502", "content": []}}),
    ])
    ev_bad = prep_run.parse_pi_json_events(bad_log)
    assert ev_bad["ok"] is False
    ok_bad, checks_bad = prep_run.verify_turn0_smoke_outcome(
        container_rc=0,
        pi_events=ev_bad,
        final_cost={"requests": 1, "errors": 0, "input_tokens": 100, "output_tokens": 10},
        relay_rows=[{"status": 200}],
        telemetry_path=tel,
        pre_mount_gate=gate_ok,
    )
    assert ok_bad is False
    assert checks_bad["assistant_marker_present"] is False
    assert checks_bad["pi_events_ok"] is False

    # Case B: Tool failed -> MUST FAIL
    fail_tool_log = "\n".join([
        json.dumps({"type": "tool_execution_end", "toolName": "bash", "isError": True}),
        json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "PREP_TURN0_OK {}"}]}}),
    ])
    ok_ft, checks_ft = prep_run.verify_turn0_smoke_outcome(
        container_rc=0,
        pi_events=prep_run.parse_pi_json_events(fail_tool_log),
        final_cost={"requests": 1, "errors": 0, "input_tokens": 100, "output_tokens": 20},
        relay_rows=[{"status": 200}],
        telemetry_path=tel,
        pre_mount_gate=gate_ok,
    )
    assert ok_ft is False
    assert checks_ft["tool_call_succeeded"] is False

    # Case C: Valid clean smoke with tool success, assistant marker, tokens, and telemetry -> PASS
    good_log = "\n".join([
        json.dumps({"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "check"}]}}),
        json.dumps({"type": "tool_execution_end", "toolName": "bash", "isError": False}),
        json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "PREP_TURN0_OK {\"pi\":\"1.10.0\"}"}]}}),
    ])
    ok_good, checks_good = prep_run.verify_turn0_smoke_outcome(
        container_rc=0,
        pi_events=prep_run.parse_pi_json_events(good_log),
        final_cost={"requests": 2, "errors": 0, "input_tokens": 500, "output_tokens": 80},
        relay_rows=[{"status": 200}, {"status": 200}],
        telemetry_path=tel,
        pre_mount_gate=gate_ok,
    )
    assert ok_good is True
    assert checks_good["telemetry_exported"] is True


def test_p1_02_formal_non_empty_prep_out_and_freshness_binding(tmp_path: Path) -> None:
    # 1. Non-empty work/prep_out blocks formal run_container_session before launching Docker
    run_dir = tmp_path / "run_dirty"
    stale_out = run_dir / "work" / "prep_out"
    stale_out.mkdir(parents=True)
    (stale_out / "DEV_BRIEF_OBJECTIVE.md").write_text("stale old brief\n", encoding="utf-8")
    args = prep_run.parse_args([
        "--slug", "new-comp",
        "--run-dir", str(run_dir),
        "--skip-fetch",
        "--fetched-dir", str(tmp_path / "fetched"),
    ])
    rc = prep_run.run_container_session(args, fetched_dir=tmp_path / "fetched", preflight_receipt={"runtime": {}})
    assert rc == 1
    rec = json.loads((run_dir / "PREP_RECEIPT.json").read_text(encoding="utf-8"))
    assert rec["ok"] is False
    assert rec["error_code"] == "non_empty_prep_out"

    # 2. verify_formal_run_outcome blocks stale files or mismatched slug/run_id
    prep_dir, fetch_dir = _make_clean_prep_dirs(tmp_path / "formal_case")
    (prep_dir / "PREP_MANIFEST.json").write_text(
        json.dumps({
            "slug": "wrong-comp",
            "run_id": "prep-run-old",
            "rule0_no_strategy_coaching": True,
            "zero_credentials": True,
            "submissions_performed": 0,
        }),
        encoding="utf-8",
    )
    ok_mis, checks_mis, grep_mis = prep_run.verify_formal_run_outcome(
        container_rc=0,
        pi_events={"ok": True, "final_stop_reason": "stop"},
        finish_requested={"ts_utc": "2026-12-16T00:00:00Z"},
        prep_out_dir=prep_dir,
        fetched_dir=fetch_dir,
        run_id="prep-run-current",
        slug="expected-comp",
        run_started_at=0.0,
    )
    assert ok_mis is False
    assert checks_mis["guard_ok"] is False
    assert any(v["type"] == "manifest_slug_mismatch" for v in grep_mis["violations"])


def test_p1_03_pre_mount_zero_cred_gate_and_discussion_scrubbing(tmp_path: Path) -> None:
    # Existing brief with .env or disallowed .py is rejected before mount
    eb_dir = tmp_path / "existing_brief"
    eb_dir.mkdir()
    (eb_dir / "brief.md").write_text("# Old brief\n", encoding="utf-8")
    (eb_dir / ".env").write_text("OPENAI_API_KEY=sk-proj-secret1234567890123456\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        prep_run.stage_existing_brief_safe(eb_dir, tmp_path / "stage_eb")

    eb_dir2 = tmp_path / "existing_brief_py"
    eb_dir2.mkdir()
    (eb_dir2 / "helper.py").write_text("print(1)\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        prep_run.stage_existing_brief_safe(eb_dir2, tmp_path / "stage_eb2")

    # Pre-mount gate rejects a secret hidden inside fetched_dir .ipynb
    fetched = tmp_path / "fetched_dirty"
    (fetched / "public_intel" / "notebooks" / "a__b").mkdir(parents=True)
    (fetched / "public_intel" / "notebooks" / "a__b" / "b.ipynb").write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": ["KEY='tvly-realkeysecret1234567890'\n"]}]}),
        encoding="utf-8",
    )
    pub_cfg = tmp_path / "cfg"
    pub_cfg.mkdir()
    sk_dir = tmp_path / "skills"
    sk_dir.mkdir()
    gate = prep_run.run_pre_mount_zero_cred_gate(fetched_dir=fetched, public_cfg=pub_cfg, skills_dir_host=sk_dir)
    assert gate["ok"] is False
    assert any(v["type"] == "secret_leak" for v in gate["violations"])

    # Discussion bodies and replies are scrubbed before writing
    class SecretDiscussClient(FakeKaggleClient):
        def rpc(self, service: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
            if f"{service}/{method}" == "discussions.DiscussionApiService/GetTopic":
                return {
                    "topic": {
                        "id": payload["id"],
                        "title": "Topic with tvly-secretvalue1234567890",
                        "authorName": "alice",
                        "postDate": "2026-12-01T10:00:00Z",
                        "content": "<p>Body leaked sk-proj-livekey12345678901234</p>",
                    }
                }
            return super().rpc(service, method, payload)

    out_scrub = tmp_path / "fetched_scrub"
    fki.fetch_kaggle_intel(slug="demo-scrub", out_dir=out_scrub, client=SecretDiscussClient())
    disc_txt = (out_scrub / "public_intel" / "DISCUSS.jsonl").read_text(encoding="utf-8")
    assert "tvly-secretvalue1234567890" not in disc_txt
    assert "sk-proj-livekey12345678901234" not in disc_txt


def test_p1_04_guard_secret_precision_ipynb_and_large_file(tmp_path: Path) -> None:
    # Whole-line words like "latest" or "sample_submission.csv" must NOT exempt real tokens
    assert len(prep_guard._scan_secrets("a.md", ["latest KGAT_realvalue998877665544"])) == 1
    assert len(prep_guard._scan_secrets("a.md", ["sample_submission.csv KGAT_realvalue998877665544"])) == 1
    # Token-level placeholder still allowed
    assert len(prep_guard._scan_secrets("a.md", ["KGAT_placeholder_000000000"])) == 0

    # .ipynb and .R scanned in fetch_dir
    prep_dir, fetch_dir = _make_clean_prep_dirs(tmp_path / "nb_scan")
    (fetch_dir / "public_intel" / "notebooks" / "u__n").mkdir(parents=True)
    (fetch_dir / "public_intel" / "notebooks" / "u__n" / "n.ipynb").write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": ["k = 'tvly-liveleakabcdef12345678'"]}]}),
        encoding="utf-8",
    )
    rep_nb = prep_guard.audit_prep_outputs(prep_dir, fetch_dir=fetch_dir)
    assert rep_nb["ok"] is False
    assert any(v["type"] == "secret_leak" and v["path"].endswith("n.ipynb") for v in rep_nb["violations"])

    # File > 8 MiB is NOT silently skipped
    big_dir = tmp_path / "big_scan"
    big_dir.mkdir()
    big_file = big_dir / "huge.jsonl"
    padding = ("x" * 1023 + "\n") * 8600  # ~8.8 MiB
    big_file.write_text(padding + '{"leak": "KGAT_aftereightmegs99887766"}\n', encoding="utf-8")
    assert big_file.stat().st_size > 8 * 1024 * 1024
    big_rep = prep_guard.scan_directory_for_secrets(big_dir, label_prefix="big")
    assert big_rep["ok"] is False
    assert any(v["type"] == "secret_leak" and v["pattern"] == "kaggle_api_token" for v in big_rep["violations"])


def test_p1_05_manifest_strict_types(tmp_path: Path) -> None:
    for idx, bad_manifest in enumerate([
        {"rule0_no_strategy_coaching": True},  # missing zero_credentials & submissions_performed
        {"rule0_no_strategy_coaching": True, "submissions_performed": 0, "zero_credentials": False},
        {"rule0_no_strategy_coaching": True, "submissions_performed": None, "zero_credentials": True},
        {"rule0_no_strategy_coaching": True, "submissions_performed": False, "zero_credentials": True},
    ]):
        pdir, fdir = _make_clean_prep_dirs(tmp_path / f"m_{idx}")
        (pdir / "PREP_MANIFEST.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
        rep = prep_guard.audit_prep_outputs(pdir, fetch_dir=fdir)
        assert rep["ok"] is False, f"bad manifest #{idx} unexpectedly passed: {bad_manifest}"


def test_p1_06_rule0_clause_level_and_direct_model_directive() -> None:
    # Neutral prefix in same line must NOT hide coaching in next sentence
    hits1 = prep_guard._scan_rule0_coaching("a.md", ["未经独立复验。Solver 必须训练模型。"])
    assert len(hits1) == 1
    # Direct model-name directive without trailing category noun must be caught
    hits2 = prep_guard._scan_rule0_coaching("a.md", ["优先训练 ResNet50。"])
    assert len(hits2) == 1
    # Pure objective rules prose remains clean
    hits3 = prep_guard._scan_rule0_coaching("a.md", [
        "官方规则要求提交文件为 submission.csv.zip，具体模型选型仍由 Solver 赛中自主决定。"
    ])
    assert hits3 == []


def test_p1_07_shared_cross_run_dr_daily_ledger(tmp_path: Path) -> None:
    class StubDR:
        def __init__(self, run_dir, private_dir, *, daily_ledger_path=None, **kw):
            self.daily_ledger_path = daily_ledger_path

    shared = tmp_path / "shared" / "dr-daily-ledger.json"
    m1, meta1 = prep_run.build_dr_manager_adaptive(
        StubDR,
        run_dir=tmp_path / "r1",
        private_dir=tmp_path / "priv1",
        live=True,
        requested_providers=("auto", "gpt_researcher"),
        max_per_run=6,
        max_per_day=12,
        gateway_health_url="http://127.0.0.1:18795/health",
        web_research_bin="web-research",
        search_env_file=tmp_path / "env",
        deadline=9999999999.0,
        daily_ledger_path=shared,
    )
    m2, meta2 = prep_run.build_dr_manager_adaptive(
        StubDR,
        run_dir=tmp_path / "r2",
        private_dir=tmp_path / "priv2",
        live=True,
        requested_providers=("auto", "gpt_researcher"),
        max_per_run=6,
        max_per_day=12,
        gateway_health_url="http://127.0.0.1:18795/health",
        web_research_bin="web-research",
        search_env_file=tmp_path / "env",
        deadline=9999999999.0,
        daily_ledger_path=shared,
    )
    assert m1.daily_ledger_path == m2.daily_ledger_path == shared.resolve()
    assert meta1["daily_ledger_path"] == meta2["daily_ledger_path"]


def test_p1_08_fetch_integrity_truncation_partial_and_fail_closed(tmp_path: Path) -> None:
    # Case A: Leaderboard fails on page 1 -> manifest ok=False, guard blocks
    class FailingLBClient(FakeKaggleClient):
        def rpc(self, service: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
            if f"{service}/{method}" == "competitions.CompetitionApiService/GetLeaderboard":
                raise fki.KaggleApiError("429 too many requests", status_code=429)
            return super().rpc(service, method, payload)

    out_fail = tmp_path / "fetch_fail"
    man_fail = fki.fetch_kaggle_intel(slug="demo-fail", out_dir=out_fail, client=FailingLBClient())
    assert man_fail["ok"] is False
    assert man_fail["sources"]["leaderboard"]["status"] == "failed"

    pdir, _ = _make_clean_prep_dirs(tmp_path / "guard_fail_fetch")
    rep = prep_guard.audit_prep_outputs(pdir, fetch_dir=out_fail)
    assert rep["ok"] is False
    assert any(v["type"] == "fetch_source_failed" for v in rep["violations"])

    # Case B: Leaderboard page cap reached with remaining nextPageToken -> truncated=True, status=partial
    # AND ListComments fails -> topic body preserved, topics.status=partial
    class PartialClient(FakeKaggleClient):
        def rpc(self, service: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
            if f"{service}/{method}" == "discussions.DiscussionApiService/ListComments" and payload.get("topicId") == 9001:
                raise fki.KaggleApiError("503 comment timeout", status_code=503)
            return super().rpc(service, method, payload)

    out_part = tmp_path / "fetch_part"
    man_part = fki.fetch_kaggle_intel(
        slug="demo-part",
        out_dir=out_part,
        client=PartialClient(),
        max_lb_pages=1,  # FakeKaggleClient returns nextPageToken="p2" on page 1
    )
    assert man_part["ok"] is True
    assert man_part["sources"]["leaderboard"]["truncated"] is True
    assert man_part["sources"]["leaderboard"]["status"] == "partial"
    assert man_part["sources"]["topics"]["status"] == "partial"
    assert 9001 in man_part["sources"]["topics"]["partial_topics"]
    # Topic 9001 main post body was preserved despite ListComments failure!
    t9001 = (out_part / "public_intel" / "topics" / "9001.md").read_text(encoding="utf-8")
    assert "Are discontinuous segments merged?" in t9001


def test_p1_09_unicode_line_separators_in_jsonl_and_lookup(tmp_path: Path) -> None:
    class UnicodeClient(FakeKaggleClient):
        def rpc(self, service: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
            if f"{service}/{method}" == "discussions.DiscussionApiService/GetTopic" and payload["id"] == 9001:
                return {
                    "topic": {
                        "id": 9001,
                        "title": "Unicode test",
                        "authorName": "alice",
                        "postDate": "2026-12-01T10:00:00Z",
                        "rawMarkdown": "LineA\u2028LineB\u0085LineC special_unicode_hit",
                    }
                }
            return super().rpc(service, method, payload)

    out_u = tmp_path / "fetch_unicode"
    fki.fetch_kaggle_intel(slug="demo-unicode", out_dir=out_u, client=UnicodeClient())
    lookup = out_u / "public_intel" / "lookup.py"
    for cmd in (["summary", "--json"], ["search", "special_unicode_hit", "--json"], ["topic", "9001", "--json"]):
        cp = subprocess.run([sys.executable, str(lookup), *cmd], capture_output=True, text=True, check=True)
        doc = json.loads(cp.stdout)
        assert doc is not None
    # prep_run._read_jsonl_lf also handles U+2028 / U+0085
    rows = prep_run._read_jsonl_lf(out_u / "public_intel" / "DISCUSS.jsonl")
    assert any("special_unicode_hit" in str(r.get("text", "")) for r in rows)


def test_p2_01_to_p2_06_fixes(tmp_path: Path) -> None:
    # P2-01: BoundedWebSearch instantiated even when env file is missing
    class DummyBoundedSearch:
        def __init__(self, env_path, *, max_calls_per_run=None, audit_log=None):
            self.env_path = env_path
            self.max_calls_per_run = max_calls_per_run

        def search(self, provider, query, limit=5):
            return {"ok": True, "provider": provider, "query": query, "limit": limit}

    bs = prep_run.build_web_search_adaptive(DummyBoundedSearch, tmp_path / "nonexistent.env", max_calls_per_run=20)
    assert bs.search("github", "unet", limit=3)["ok"] is True

    # P2-02: SKILL.md has valid YAML frontmatter with name & description
    skill_txt = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
    assert skill_txt.startswith("---\n")
    head = skill_txt.split("---", 2)[1]
    assert "name: prep-agent" in head
    assert "description:" in head

    # P2-03: Raw HTML anchor /datasets/org/html-only-ds discovered before stripping HTML
    class HtmlLinkClient(FakeKaggleClient):
        def rpc(self, service: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
            if f"{service}/{method}" == "discussions.DiscussionApiService/GetTopic" and payload["id"] == 9001:
                return {
                    "topic": {
                        "id": 9001,
                        "title": "Dataset link",
                        "authorName": "alice",
                        "postDate": "2026-12-01T10:00:00Z",
                        "content": '<p>Data is available <a href="/datasets/org/html-only-ds">here</a>.</p>',
                    }
                }
            return super().rpc(service, method, payload)

    out_html = tmp_path / "fetch_html"
    man_html = fki.fetch_kaggle_intel(slug="demo-html", out_dir=out_html, client=HtmlLinkClient())
    assert "org/html-only-ds" in man_html["discovered_datasets"]

    # P2-04: lookup.py notebook exact ref wins over higher-voted prefix match + ambiguous error
    nb_base = tmp_path / "nb_exact"
    (nb_base / "notebooks" / "bob__demo-v2").mkdir(parents=True)
    (nb_base / "notebooks" / "bob__demo").mkdir(parents=True)
    (nb_base / "notebooks" / "bob__demo-v2" / "demo-v2.py").write_text("# v2\n", encoding="utf-8")
    (nb_base / "notebooks" / "bob__demo" / "demo.py").write_text("# v1 exact\n", encoding="utf-8")
    (nb_base / "NOTEBOOKS.json").write_text(
        json.dumps({
            "notebooks": [
                {"ref": "bob/demo-v2", "title": "V2", "votes": 99, "local_dir": "notebooks/bob__demo-v2", "source_file": "notebooks/bob__demo-v2/demo-v2.py"},
                {"ref": "bob/demo", "title": "V1", "votes": 1, "local_dir": "notebooks/bob__demo", "source_file": "notebooks/bob__demo/demo.py"},
            ]
        }),
        encoding="utf-8",
    )
    lp = nb_base / "lookup.py"
    lp.write_text(fki.LOOKUP_PY_SOURCE, encoding="utf-8")
    cp_exact = subprocess.run([sys.executable, str(lp), "notebook", "bob/demo", "--json"], capture_output=True, text=True, check=True)
    assert json.loads(cp_exact.stdout)["notebook"]["ref"] == "bob/demo"
    cp_amb = subprocess.run([sys.executable, str(lp), "notebook", "bob/de", "--json"], capture_output=True, text=True, check=False)
    assert cp_amb.returncode == 1
    assert "candidates" in json.loads(cp_amb.stdout)

    # P2-05: --max-advisor capped at 0..30
    with pytest.raises(SystemExit):
        prep_run.parse_args(["--slug", "demo", "--run-dir", str(tmp_path / "r"), "--max-advisor", "31"])
    ok_args = prep_run.parse_args(["--slug", "demo", "--run-dir", str(tmp_path / "r"), "--max-advisor", "30"])
    assert ok_args.max_advisor == 30

    # P2-06: Guard distinguishes prohibitive rule citation from actual submission execution
    assert prep_guard._scan_submission_writes("brief.md", ["官方规则禁止执行 rsi submit。"]) == []
    assert prep_guard._scan_submission_writes("brief.md", ["Do not run kaggle competitions submit in prep mode."]) == []
    assert len(prep_guard._scan_submission_writes("brief.md", ["官方规则禁止提交。Ran kaggle competitions submit -c demo -f sub.csv"])) == 1
    assert len(prep_guard._scan_submission_writes("brief.md", ["已执行 rsi submit 并成功上传"])) == 1
