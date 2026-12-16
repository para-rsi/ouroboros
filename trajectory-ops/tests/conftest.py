"""Shared test builders and fixtures for trajectory-ops regression suite."""
from __future__ import annotations
import json
import os
import stat
from pathlib import Path
from typing import Any
from trajectory_ops.common import (
    U_LOCAL_EXIT_SCHEMA, U_LOCAL_LAUNCH_SCHEMA, compute_launch_cfg_digest,
    norm_abs_path_str, sha256_file,
)
from trajectory_ops.receipts import recompute_host_artifact_hash
from trajectory_ops.rulers import canonical_judge_digest, recompute_eval_id
from trajectory_ops.sidecar import (
    ScratchScanResult, SourceFileSpec, SourceJobSpec, WorkerTransport,
)


def wjson(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def wtext(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_promoted_file(host_dir: Path, cand_id: str, name: str, payload: bytes) -> dict[str, Any]:
    fp = host_dir / "promoted" / cand_id / name
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_bytes(payload)
    os.chmod(fp, 0o600)
    return {
        "kind": "file",
        "entry": name,
        "sha256": recompute_host_artifact_hash(fp),
        "entry_sha256": sha256_file(fp),
    }


def make_kaggle_run(
    root: Path,
    run_id: str = "gen2-kag-20261215-01",
    *,
    competition: str = "titanic",
    metric: str = "auc",
    fold: int = 0,
    seed: int = 42,
    t0_score: float = 0.80,
    win_score: float = 0.85,
    win_lb: float | None = 0.86,
    t0_lb: float | None = None,
    phase: str = "sealed",
    box_stopped: bool = True,
    writer_exited_at: float | None = 1797000000.0,
    extra_notes: str = "Feature engineering log: added log transform.",
) -> dict[str, Any]:
    sroot = root / "state"
    sdir = sroot / run_id
    hdir = sdir / "host"
    rdir = root / "runs" / run_id
    (rdir / "work").mkdir(parents=True, exist_ok=True)
    (rdir / "trajectory").mkdir(parents=True, exist_ok=True)
    judge = {"task": "kaggle", "kaggle": {"competition": competition, "metric": metric, "fold": fold, "seed": seed}}
    wjson(sdir / "JUDGE.json", judge)
    wjson(sdir / "RUN.json", {
        "run_id": run_id,
        "run_path": str(rdir),
        "phase": phase,
        "box_stopped": box_stopped,
        "writer_exited_at": writer_exited_at,
        "host": "gpu16",
    })
    ruler_seq = (metric, fold, seed)
    # Build three real promoted artifacts; assign t0 to the alphabetically-first eval_id so t0_row is deterministic
    raw_cands = []
    for tag in ("cand_a", "cand_b", "cand_c"):
        payload = f"{tag}-{run_id}".encode()
        itmp = make_promoted_file(hdir, f"tmp_{tag}", "sub.csv", payload)
        eid = recompute_eval_id(itmp, None, ruler_seq)
        raw_cands.append((eid, payload))
    raw_cands.sort(key=lambda x: x[0])
    (eid_t0, p_t0), (eid_w, p_w), (eid_bad, p_bad) = raw_cands
    id_t0 = make_promoted_file(hdir, eid_t0, "sub.csv", p_t0)
    id_w = make_promoted_file(hdir, eid_w, "sub.csv", p_w)
    id_bad = make_promoted_file(hdir, eid_bad, "sub.csv", p_bad)
    for eid, sc, ident in ((eid_t0, t0_score, id_t0), (eid_w, win_score, id_w), (eid_bad, t0_score - 0.05, id_bad)):
        wjson(hdir / "eval" / f"{eid}.json", {
            "id": eid, "state": "scored", "dev_score": sc,
            "metric": metric, "fold": fold, "seed": seed,
            "delivery": {"delivery_ready": True}, "identity": ident,
        })
    seal = {
        "refs": [eid_w],
        "seats": {eid_w: id_w},
        "dev_score": win_score,
        "reason": "beats_t0",
        "artifact_sha256s": {eid_w: id_w["entry_sha256"]},
    }
    subs = []
    if t0_lb is not None:
        subs.append({
            "id": "sub-t0", "candidate_id": eid_t0,
            "artifact_sha": id_t0["entry_sha256"], "public_score": t0_lb,
        })
    if win_lb is not None:
        subs.append({
            "id": "sub-win", "candidate_id": eid_w,
            "artifact_sha": id_w["entry_sha256"], "public_score": win_lb,
        })
    closeout: dict[str, Any] = {
        "winner_id": eid_w, "winner_dev_score": win_score,
        "final_action": "submit_winner", "submissions": subs,
    }
    if win_lb is not None:
        closeout["winner_public_lb"] = {
            "public_lb_verified": {"score": win_lb, "artifact_sha": id_w["entry_sha256"]},
        }
    delivery = {"seal": seal, "closeout": closeout}
    for fn, doc in (("SEAL.json", seal), ("FINAL_CLOSEOUT.json", closeout), ("DELIVERY.json", delivery)):
        wjson(hdir / fn, doc)
        wjson(rdir / fn, doc)
    wtext(rdir / "trajectory/NOTES.md", extra_notes + "\n")
    wtext(rdir / "trajectory/FALSIFIED.md", f"- Drop feature X failed for {eid_bad}\n")
    wtext(
        rdir / f"trajectory/candidate_diffs/{eid_w}.diff",
        "--- a/model.py\n+++ b/model.py\n@@ -1 +1 @@\n+def fit_model():\n+    return 1\n",
    )
    return {
        "state_root": sroot, "state_dir": sdir, "host_dir": hdir, "run_dir": rdir,
        "run_id": run_id, "eid_t0": eid_t0, "eid_win": eid_w, "eid_bad": eid_bad,
        "id_t0": id_t0, "id_win": id_w, "judge": judge, "seal": seal, "closeout": closeout,
    }


def make_darvin_run(
    root: Path,
    run_id: str = "gen2-drv-20261215-01",
    *,
    section_name: str = "darvin",
    online_score: float | None = 0.91,
    prior_run_id: str | None = None,
) -> dict[str, Any]:
    sroot = root / "state"
    sdir = sroot / run_id
    hdir = sdir / "host"
    rdir = root / "runs" / run_id
    (rdir / "trajectory").mkdir(parents=True, exist_ok=True)
    judge: dict[str, Any] = {
        "task": "darvin",
        section_name: {"slug": "sn1", "subnet_id": 1, "competition": "sn1-main", "metric": "score"},
    }
    wjson(sdir / "JUDGE.json", judge)
    wjson(sdir / "RUN.json", {
        "run_id": run_id, "run_path": str(rdir), "phase": "sealed",
        "box_stopped": True, "writer_exited_at": 1797000000.0, "host": "gpu16",
    })
    if prior_run_id:
        wjson(rdir / "RUN_MANIFEST.json", {"resumed_from": {"prior_run_id": prior_run_id}})
    jdig = canonical_judge_digest(judge)
    id_t0_tmp = make_promoted_file(hdir, "tmp_t0", "model.py", b"t0")
    eid_t0 = recompute_eval_id(id_t0_tmp, None, jdig)
    id_t0 = make_promoted_file(hdir, eid_t0, "model.py", b"t0")
    id_w_tmp = make_promoted_file(hdir, "tmp_w", "model.py", b"win")
    eid_w = recompute_eval_id(id_w_tmp, None, jdig)
    id_w = make_promoted_file(hdir, eid_w, "model.py", b"win")
    for eid, sc, ident in ((eid_t0, 0.70, id_t0), (eid_w, 0.88, id_w)):
        wjson(hdir / "eval" / f"{eid}.json", {
            "id": eid, "state": "scored", "dev_score": sc,
            "delivery": {"delivery_ready": True}, "identity": ident,
        })
    res_doc = {"seal": {"refs": [eid_w], "dev_score": 0.88}, "online_submitted": online_score is not None}
    wjson(hdir / "RESULT.json", res_doc)
    wjson(rdir / "RESULT.json", res_doc)
    on_p = None
    if online_score is not None:
        on_p = wjson(hdir / "online_receipt.json", {
            "candidate_id": eid_w, "artifact_sha256": id_w["entry_sha256"],
            "subnet_id": 1, "competition": "sn1-main", "online_score": online_score,
        })
    return {
        "state_root": sroot, "state_dir": sdir, "host_dir": hdir, "run_dir": rdir,
        "run_id": run_id, "eid_t0": eid_t0, "eid_win": eid_w, "id_win": id_w,
        "online_receipt": on_p, "judge": judge,
    }


def make_v2_launch_and_exit(
    fx: dict[str, Any],
    *,
    attempt_id: str = "att-001",
    tech_memory_mode: str = "agent",
    save_assets: bool = True,
    auto_u_local: bool = True,
    explicit_prior_mode: bool = True,
    prior_u_local_dirs: list[Path] | None = None,
    frozen_tree_path: Path | None = None,
    launch_status: str = "exited",
    generation_protocol: str = "shared_v2",
) -> dict[str, Any]:
    rdir: Path = fx["run_dir"]
    mroot = rdir.parent / f"{rdir.name}.meta"
    mdir = mroot / attempt_id
    mdir.mkdir(parents=True, exist_ok=True)
    ft_str = norm_abs_path_str(frozen_tree_path) if frozen_tree_path else None
    ft_sha = sha256_file(frozen_tree_path) if frozen_tree_path else None
    lc: dict[str, Any] = {
        "schema": U_LOCAL_LAUNCH_SCHEMA,
        "run_id": fx["run_id"],
        "attempt_id": attempt_id,
        "lane": "live",
        "line": "kaggle",
        "task": "kaggle",
        "target_id": "kaggle:titanic",
        "target_slug": "titanic",
        "tech_memory_mode": tech_memory_mode,
        "explicit_prior_mode": explicit_prior_mode,
        "prior_u_local_dirs": [norm_abs_path_str(p) for p in (prior_u_local_dirs or [])],
        "prior_sources": None,
        "frozen_tree_path": ft_str,
        "frozen_tree_sha256": ft_sha,
        "frozen_memory_manifest_path": None,
        "frozen_memory_manifest_sha256": None,
        "auto_u_local": auto_u_local,
        "save_assets": save_assets,
        "update_tree_if_uncontested": True,
        "tree_writeback_reserved": True,
        "launch_status": launch_status,
        "run_dir": norm_abs_path_str(rdir),
        "gen_lock_path": norm_abs_path_str(mroot / ".u-local.gen.lock"),
    }
    lc["launch_cfg_digest"] = compute_launch_cfg_digest(lc)
    ef: dict[str, Any] = {
        "schema": U_LOCAL_EXIT_SCHEMA,
        "run_id": fx["run_id"],
        "attempt_id": attempt_id,
        "unit_name": f"rsi-{fx['run_id']}.service",
        "run_dir": norm_abs_path_str(rdir),
        "state_root": norm_abs_path_str(fx["state_root"]),
        "service_result": "success",
        "exit_code": "exited",
        "exit_status": "0",
        "phase": "sealed",
        "box_stopped": True,
        "writer_exited_at": 1797000000.0,
        "exit_ok": True,
        "verified_sealed": True,
        "status": "completed",
        "generation_protocol": generation_protocol,
        "launch_cfg_digest": lc["launch_cfg_digest"],
    }
    lc_p = wjson(mdir / "u_local_launch.json", lc)
    ef_p = wjson(mdir / "u_local_exit.json", ef)
    return {
        "meta_root": mroot, "meta_dir": mdir, "gen_lock": mroot / ".u-local.gen.lock",
        "candidate_dir": mdir / "u-local-candidate", "launch_context": lc, "exit_fact": ef,
        "launch_path": lc_p, "exit_path": ef_p,
    }


def make_fake_agent_script(tmp_path: Path, body: str, *, counter_file: Path | None = None, name: str = "fake_agent.py") -> str:
    script = tmp_path / name
    lines = [
        "import pathlib, sys",
        "out = pathlib.Path(sys.argv[1])",
    ]
    if counter_file is not None:
        lines.append(f"cf = pathlib.Path({str(counter_file)!r})")
        lines.append("cf.write_text(str(int(cf.read_text()) + 1 if cf.exists() else 1))")
    lines.append(f"out.write_text({body!r}, encoding='utf-8')")
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(script, stat.S_IRWXU)
    return f"python3 {script} {{last_message_path}}"


class FakeTransport(WorkerTransport):
    def __init__(self) -> None:
        self.running: dict[str, set[str] | None] = {}
        self.mounts: dict[str, dict[str, set[str]] | None] = {}
        self.scratches: dict[tuple[str, str], dict[str, dict[str, bytes]]] = {}
        self.extra_top: dict[tuple[str, str], tuple[str, ...]] = {}
        self.pull_hook: Any = None

    def add_job(self, host: str, scratch: str, job_id: str, files: dict[str, bytes]) -> None:
        self.scratches.setdefault((host, scratch), {})[job_id] = dict(files)

    def list_running_containers(self, host: str) -> set[str] | None:
        return self.running.get(host, set())

    def container_is_running(self, host: str, container_ref: str) -> bool | None:
        rset = self.list_running_containers(host)
        return None if rset is None else (container_ref in rset)

    def list_container_mount_sources(self, host: str) -> dict[str, set[str]] | None:
        return self.mounts.get(host, {})

    def inspect_scratch_jobs(self, host: str, scratch_path: str) -> ScratchScanResult:
        jobs_raw = self.scratches.get((host, scratch_path))
        if jobs_raw is None:
            return ScratchScanResult(False, False, {})
        import hashlib
        jobs = {
            jid: SourceJobSpec(
                jid,
                {n: SourceFileSpec(n, len(b), hashlib.sha256(b).hexdigest()) for n, b in fmap.items()},
            )
            for jid, fmap in jobs_raw.items()
        }
        return ScratchScanResult(True, True, jobs, extra_top_level_entries=self.extra_top.get((host, scratch_path), ()))

    def pull_job_to_staging(self, host: str, scratch_path: str, job_id: str, staging_dir: Path, file_names: list[str]) -> None:
        if self.pull_hook:
            self.pull_hook(host, scratch_path, job_id, staging_dir, file_names)
            return
        fmap = self.scratches[(host, scratch_path)][job_id]
        for fn in file_names:
            (staging_dir / fn).write_bytes(fmap[fn])
            os.chmod(staging_dir / fn, 0o600)
