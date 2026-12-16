"""Regression tests for Item #470: artifacts.capture() mode normalization and warm seed_work() parity."""
from __future__ import annotations

from pathlib import Path
import pytest

from integrations.ouroboros_core._contracts import artifact_hash
from integrations.ouroboros_core.artifacts import Artifacts
from integrations.ouroboros_ops.kaggle_runtime import seed_work
from integrations.ouroboros_ops import launch_memory


def test_capture_normalizes_modes_matching_seed_work_and_bind_champion(tmp_path: Path) -> None:
    # 1. Build an immutable promoted directory matching pre-slim80 intern() modes (0o444 / 0o555, dirs 0o755)
    promoted = tmp_path / "prior_promoted" / "e-prior"
    (promoted / "sub").mkdir(parents=True)
    sub_zip = promoted / "submission.csv.zip"
    script = promoted / "run.sh"
    nested = promoted / "sub" / "notes.txt"
    sub_zip.write_bytes(b"zip-bytes-v1")
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    nested.write_text("hello\n", encoding="utf-8")

    sub_zip.chmod(0o444)
    script.chmod(0o555)
    nested.chmod(0o444)
    (promoted / "sub").chmod(0o755)
    promoted.chmod(0o755)

    prior_sha = artifact_hash(promoted)

    # 2. Seed a new run's work dir (seed_work adds | 0o200 -> 0o644 / 0o755)
    work = tmp_path / "new_run" / "work"
    work.mkdir(parents=True)
    seed_rel = seed_work(promoted, work)
    assert seed_rel == "candidate"
    assert (work / "candidate" / "submission.csv.zip").stat().st_mode & 0o777 == 0o644
    assert (work / "candidate" / "run.sh").stat().st_mode & 0o777 == 0o755

    # 3. Capture from work/candidate must normalize modes back to 0o444/0o555 before hashing
    arts = Artifacts(tmp_path / "host")
    t0 = arts.capture(work, {"artifact": seed_rel, "entry": "submission.csv.zip"}, ruler="r1")
    assert t0["identity"]["sha256"] == prior_sha

    # Captured promoted files on disk must be read-only (& 0o555) and dirs owner-rwx (| 0o700)
    stored = arts.promoted / t0["id"]
    assert (stored / "submission.csv.zip").stat().st_mode & 0o777 == 0o444
    assert (stored / "run.sh").stat().st_mode & 0o777 == 0o555
    assert (stored / "sub" / "notes.txt").stat().st_mode & 0o777 == 0o444
    assert (stored / "sub").stat().st_mode & 0o777 == 0o755

    # 4. bind_champion() must succeed cleanly against the prior promoted sha
    delivery = {
        "source_id": "run:prior",
        "candidate_id": "e-prior",
        "artifact_sha": prior_sha,
        "entry_sha256": t0["identity"]["entry_sha256"],
        "dev_score": 0.906352,
        "public_lb_score": 0.8954,
    }
    launch_memory.bind_champion(t0, delivery)
    assert t0["dev_score"] == 0.906352
    assert t0["verified_lb"] == 0.8954

    # 5. Duplicate capture (dst already exists) and error path must clean up TemporaryDirectory cleanly
    t0_dup = arts.capture(work, {"artifact": seed_rel, "entry": "submission.csv.zip"}, ruler="r1")
    assert t0_dup["id"] == t0["id"]
    with pytest.raises(ValueError, match="candidate entry must be a regular file"):
        arts.capture(work, {"artifact": seed_rel, "entry": "missing.zip"}, ruler="r1")
    assert not list((tmp_path / "host").glob("capture-*"))


def test_ouroboros_run_prior_notes_mountpoint_precreated_and_skipped_with_explicit_memory() -> None:
    src = (Path(__file__).resolve().parents[1] / "scripts" / "ouroboros_run.py").read_text(encoding="utf-8")
    assert "({}, False) if mem.summary else _rr.resolve_prior_notes_mount(args.tree)" in src
    assert '(pub / "prior-notes").mkdir(mode=0o755, exist_ok=True)' in src

