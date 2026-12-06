"""Bind the sealed Traffic scorer on GPU16 and share the public development view."""

from pathlib import Path
import os
import shutil
import tempfile

from gen2_harness.resources import ResourceLimits
from integrations.gen2_ops._host import locked, read_object, write_object
from scripts.gen2_traffic_judge import TrafficJudge, case_inputs

from .boundary import DISK4, LOCAL, local_private, private_directory

CASE = DISK4 / "rsi-replay-eval-20261205/traffic-flow"
JUDGE_CASE = LOCAL / "gen2-traffic-frozen"
RULER = ("S_state", "2030-11-public-dev", 0)


def prepare_case(source, destination):
    source, destination = Path(source).resolve(strict=True), local_private(destination)
    if not source.is_relative_to(DISK4) or not destination.is_relative_to(LOCAL):
        raise ValueError("Traffic import links public data on the GPU16 NVMe")
    source_alias = Path("/mnt/disk4/zengzhitao") / source.relative_to(DISK4)
    local_alias = Path("/mnt/disk4/zengzhitao-local")
    if not source.samefile(source_alias) or not LOCAL.samefile(local_alias):
        raise ValueError("Traffic public hardlink paths do not share the local NVMe")
    with locked(destination.with_suffix(".lock")):
        if destination.exists():
            case_inputs(destination)
            read_object(destination / "development/GEN2_JUDGE.json", "Traffic development receipt")
            return destination
        with tempfile.TemporaryDirectory(prefix="gen2-traffic-import-", dir=LOCAL) as directory:
            staged = Path(directory) / "case"
            staged.mkdir(mode=0o700)
            # Public inputs are linked from the frozen snapshot. Grader and hidden data get private inodes.
            def link_public(src, dst):
                src = source_alias / Path(src).relative_to(source)
                dst = local_alias / Path(dst).relative_to(LOCAL)
                os.link(src, dst)
                return dst

            shutil.copytree(source / "inputs", staged / "inputs", copy_function=link_public)
            for name in ("CANDIDATE_CONTRACT.md", "T0_START_RECEIPT.json"):
                shutil.copy2(source / name, staged / name)
            shutil.copytree(source / "t0_baseline", staged / "t0_baseline")
            copies = {}

            def copy_private(src, dst):
                info = os.stat(src)
                key = (info.st_dev, info.st_ino)
                if key in copies:
                    os.link(copies[key], dst)
                else:
                    shutil.copy2(src, dst)
                    if info.st_nlink > 1:
                        copies[key] = dst
                return dst

            shutil.copytree(source / "grader", staged / "grader", copy_function=copy_private,
                            ignore=lambda directory, entries: {"__pycache__", "runs", "work"} & set(entries))
            run_source = source / "grader/private/runs/T0"
            for src in run_source.rglob("receipt.json"):
                dest = staged / "grader/private/runs/T0" / src.relative_to(run_source)
                dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.copy2(src, dest)

            lock, _, _, _ = case_inputs(staged)
            # Prepare the exact existing scorer split once. Its truth directory never enters a box.
            judge = TrafficJudge(lock)
            dev = Path(directory) / "development"
            judge.development(dev)
            dev.replace(staged / "development")
            write_object(staged / "PREPARED.json", {"validation_lock": lock.version, "public_source": str(source)})
            staged.replace(destination)
    return destination


def contract(case):
    private_directory(case)
    lock, opening, receipt, _ = case_inputs(case)
    development = read_object(case / "development/GEN2_JUDGE.json", "Traffic development receipt")
    if not development["rows"]:
        raise ValueError("the frozen Traffic development view is missing its keys")
    return lock, opening, receipt


def judge_job(config, row, artifact, stage, scratch):
    case = Path(config["case"])
    lock, opening, receipt = contract(case)
    resources = config["resources"]
    judge = TrafficJudge(lock, resources=ResourceLimits(**resources),
                         python=Path(config.get("judge_python", "/usr/bin/python3.10")))
    if stage == "score":
        if row["identity"]["entry"] != "replay.py" or not artifact.is_dir():
            raise ValueError("Traffic judge requires a replay.py bundle")
        with tempfile.TemporaryDirectory(prefix="traffic-development-", dir=scratch) as folder:
            scored = judge._worker("development", Path(folder), artifact, case / "development")
        if not 0 <= scored["score"] <= 1 or not scored["rows"]:
            raise ValueError("invalid Traffic development receipt")
        return {"dev_score": scored["score"], "proxy_score": None, "sample_count": int(scored["rows"])}
    receipt = judge.run(artifact, row["identity"], "probe", scratch)
    return {key: receipt[key] for key in ("probe_ok", "queue_prefix_invariant", "blackout_rows_checked",
                                         "blackout_slots_checked", "queue_cells_checked",
                                         "official_rows", "delivery_ready")}
