# Stage A Final Closeout & Verification Report (Post-Codex Review Hardened)

Generated: 2026-12-07 (`gpu16-orca`)  
Codebase root: `/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops/`  
Rescue manifest: `/mnt/zt/disk4/trajectory-lake/l0/subagents/RESCUE_MANIFEST.json` (`0600`)  
Codex review addressed: `dispatch:ctx_8ba81fe65182` (all **9 Must-Fix + 1 Quick-Fix** resolved & verified)

---

## 1. Delivered Files & Full `pytest` Result

- `pyproject.toml`
- `trajectory_ops/__init__.py`
- `trajectory_ops/common.py` (single-segment validation, symlink-free path confinement, `0700/0600` private dir/file I/O, persistent `fcntl.flock` locks)
- `trajectory_ops/sidecar.py` (Module 1: strict exit proofs, uncached live Docker rechecks, NUL-delimited `--no-recursive` whitelist rsync, exact file-set verification, per-job/manifest `flock` single-rename atomic publish, Quick-Fix #4 newline-sensitive Tier B check)
- `trajectory_ops/receipts.py` (Module 2a: Kaggle real disk bundle/entry recomputation + non-skipping submission/winner gate; Darvin protected online receipt file verification; Research host/root byte-equal + `valid_submission=True` + path-confined byte verification)
- `trajectory_ops/rulers.py` (Module 2b: SHA256-pinned fail-closed AST operational exclusion; Kaggle authoritative `JUDGE.json` `(metric, fold, seed)` tuple binding; Research `allow_*` enforcement; scored/finite/delivered/distinct-`eval_id`/distinct-artifact pair builder with real `bug_field_join_count`)
- `trajectory_ops/redactor.py` (Module 3: fixed email boundary regexes, key + structured credential object auditing, unpadded+padded Base64 unwrap, truly independent Scanner B with zero shared regexes, pure-numeric-location zero-plaintext quarantine events, deterministic salted dynamic keys + universal collision guard, mandatory `ChainRedactionContext` + cross-lane mapper enforcement, `parent_session_id` mapping)
- `tests/test_g1_sidecar.py` (**8 / 8 passed**)
- `tests/test_g2_redactor.py` (**6 / 6 passed**)
- `tests/test_g3_receipts_rulers.py` (**6 / 6 passed**)

**Full `pytest`**: **20 / 20 passed (100%)** in 27.92s.

---

## 2. Safety Red-Line Audit

- Frozen repositories (`git status --short`):
  - `/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/`: clean (0 changes)
  - `/mnt/disk1/zengzhitao/darvin-rsi/`: clean (0 changes)
  - `/mnt/disk1/zengzhitao/rsi-research/`: only pre-existing `?? cache/` (0 changes)
- Zero `git push`.
- Source `/mnt/zt/local/gen2-*` across GPU16/03/52/81: **0 deletions / 0 writes**.
- Active / protected live runs (**7 skipped**, including newly started `darvin-word-delivery-gen2-v011-20261207-r3` caught live by uncached Docker check): **0 pulls, 0 writes, 0 locks**.
- Lake permissions (`/mnt/zt/disk4/trajectory-lake/`): **121/121 dirs `0700`**, **855/855 files `0600`**, `bad_perms = 0`, **105/105** historical L0 archived jobs intact on disk.

---

## 3. G1 Strict Exit-Proof Re-Audit & Locked Idempotency Report

Strict `exit_proof` now accepts ONLY:
1. `sealed_closeout`: `box_stopped=True` + finite `writer_exited_at` + `phase="sealed"` + bound closeout receipt (`SEAL.json`/`FINAL_CLOSEOUT.json`/`DELIVERY.json`/`RESULT.json`), AND live uncached container absence;
2. `superseded_and_stopped`: downstream `RUN_MANIFEST.json` `resumed_from` superseding + locatable `container_name`/`container_id` live-verified absent via uncached `docker ps` immediately before pull.

### Per-Host Strict-Proof Verification (Locked Idempotent Re-Run)

| Worker | Strict Verified Roots | Roots w/ Subagents | Jobs Verified (Exact Fileset + SHA256) | Tier A / B / Incomplete | Core 4 Bytes | Total Archived Bytes | Conflicts / Errors |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `gpu03` | 1 | 1 | 15 (`skipped_already_archived`) | 15 / 0 / 0 | 181,177,823 | 181,213,767 | 0 / 0 |
| `gpu16` | 7 | 3 | 19 (`skipped_already_archived`) | 19 / 0 / 0 | 568,483,423 | 568,526,063 | 0 / 0 |
| `gpu81` | 3 | 3 | 46 (`skipped_already_archived`) | 46 / 0 / 0 | 785,438,634 | 785,551,781 | 0 / 0 |
| **Strict Total** | **11** | **7** | **80 / 80 (100% SHA + fileset)** | **80 / 0 / 0** | **1,535,099,880** | **1,535,291,611** | **0 / 0** |

### Strict Classification Breakdown Across All 30 Discovered Runs
- **Strong `sealed_closeout` (8 roots / 74 jobs)**:
  - `gen2-quantum-r12` (5), `gen2-quantum-r12b` (8), `gen2-quantum-r13` (15), `gen2-quantum-r14` (32), `gen2-quantum-r15b` (9), `gen2-ntl-r6b` (5), `darvin-obstacle270-gen2-smoke-20261207-r1` (0), `rsi-research-insults-gen2-smoke-20261207-r2` (0).
- **Strong `superseded_and_stopped` (3 roots / 6 jobs)**:
  - `darvin-ppt322-gen2-v011-20261207-r1` (6), `darvin-ppt322-gen2-v011-20261207-r1-resume1` (0), `darvin-ppt322-gen2-v011-20261207-r1-resume2` (0) — each verified superseded via `resumed_from` with locatable container ID/name verified absent live.
- **Weak-exit legacy preserved (`pending_verification`, `strict_exit_proof_status="weak_exit_legacy_preserved"`, 3 roots / 25 L0 jobs preserved untouched on disk, NO new auto-pull)**:
  - `gen2-ntl-r6-20261207-1039` (gpu52, `phase=starting`, no closeout receipt, 8 L0 jobs preserved)
  - `gen2-ntl-r6c-20261207-1339` (gpu81, `phase=starting`, `writer_exited_at=None`, no closeout receipt, 5 L0 jobs preserved)
  - `gen2-quantum-r15-20261207-1042` (gpu81, `phase=starting`, no closeout receipt, 12 L0 jobs preserved)
- **Other `pending_verification` (9 roots / 0 L0 jobs, fail-closed skipped)**:
  - 5 traffic replay/fixture runs without `SEAL`/`FINAL_CLOSEOUT`/`RESULT` (`20261206T0512Z`, `0531Z-r2`, `0543Z-r3`, `0706Z`, `0712Z`, `gen2-batch2-traffic-fixture-r1` -> 6 total incl. `0531Z-r2`), `gen2-ntl-r6d-20261207-1544`, `gen2-quantum-r16-20261207-1544`, `rsi-research-insults-gen2-smoke-20261207-r1` (`missing_or_invalid_run_json`).
- **Active / protected skipped (`skipped_active`, 7 roots, 0 reads/writes)**:
  - `darvin-ppt322-gen2-v011-20261207-r1-resume3`, `darvin-word-coldstart-gen2-v011-20261207-r2`, `darvin-word-delivery-gen2-v011-20261207-r3` (live-detected), `darvin-word-docx-dev-gen2-v011-20261207-r1`, `gen2-enveda-r1-gpu81-20261207-1722`, `gen2-ntl-r6e-gpu03-20261207-1656`, `gen2-quantum-r16b-gpu81-20261207-1656`.

---

## 4. G2 Hard Redactor & Independent Dual-Scanner Report

- **Synthetic canary suite**: **72 canaries** (expanded from 60 to cover `mailto:a@b.com`, `a@b.com(`, `\a@b.com`, `a@b.com.`, structured Kaggle `{username, key}`, generic `token`/`secret`, unpadded standard & URL-safe Base64, secrets & host paths in dict keys, `parent_session_id`).
  - Recall: **72 / 72 (100.0%)**
  - Scanner A & truly independent Scanner B hits on redacted output: **0 / 0**; unknown carriers: **0**
  - Independent dual detection verified on all 8 Codex-reported vectors: **BOTH Scanner A and Scanner B catch 8/8** with **0** raw secret/key/type strings in quarantine output.
- **Legitimate SHA256 / git commit / code constants corpus**: **120 items**, over-redaction FP = **0 / 120 (0.0% <= 1.0%)**.
- **Must-Fix #6 & #7 regressions**:
  - Quarantine JSON verified free of injected secret values, raw malicious dict keys, and raw unknown block `type` strings (pure numeric `record[i].entry[j]` locations only).
  - Distinct host-path dict keys receive deterministic salted suffixes (`[REDACTED_PATH_<8hex>]`) with collision guard (0 overwrites); cross-lane `ChainIdMapper` injection raises `ValueError`; `parent_session_id` deterministically maps to parent `session_id`.
- **Real historical read-only in-memory dry-run** (mandatory `ChainRedactionContext`, zero plaintext logged):
  - `quantum-r14` (1,906 lines / 13,995,871 B): `status=passed`, `opaque=869`, `meta=258`, `trunc=45`, `scanA=0`, `scanB=0`, `unk=0`.
  - `ppt-r1` (344 lines / 3,213,678 B): `status=passed`, `opaque=121`, `meta=14`, `trunc=32`, `scanA=0`, `scanB=0`, `unk=0`.
  - `disk3/darvin-rsi` rollout (78 lines / 383,161 B): `status=passed`, `opaque=2`, `meta=25`, `trunc=0`, `scanA=0`, `scanB=0`, `unk=0`.

---

## 5. G3 Authoritative Receipts & Dual-Key Semantic Ruler Report

- **Pinned SHA256 + AST static audit (`darvin.public_receipts_dir`)**:
  - `ppt322_host_eval.py` (`c7618e3ecbedd1b6501a8d5559d3f67b33175b1b1c9ca7394a3ef236f8c137b6`): `sha_pinned_ok=True`, `verified_unread=True`, `hits=0`.
  - `obstacle270.py` (`2e898a94ee57579cd4296293f23c6c2e5472f0dc295004f201d9a4d535abe896`): `sha_pinned_ok=True`, `verified_unread=True`, `hits=0`.
  - Disabling AST audit, unpinned script SHA, or `eval`/`exec` in script all fail closed (keep field in hash).
- **Per-Run Real Historical Verification (52 rows across 11 runs)**:

| Run ID | Total Rows | `eval_id` Verified | `scored` Eligible | Unscored Filtered (`queued`/`running`) | Inherited Backtracked | Wrong Ruler | `ruler_id` Prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `darvin-ppt322-...-r1` | 4 | 4 | 1 | 3 | 0 | 0 | `ruler-v1-91a008cc90854...` |
| `darvin-ppt322-...-r1-resume1` | 4 | 4 | 1 | 3 | 4 | 0 | `ruler-v1-91a008cc90854...` |
| `darvin-ppt322-...-r1-resume2` | 5 | 5 | 1 | 4 | 4 | 0 | `ruler-v1-91a008cc90854...` |
| `darvin-obstacle270-...-r1` | 11 | 11 | 11 | 0 | 0 | 0 | `ruler-v1-e782a0e3a34ee...` |
| `rsi-research-insults-...-r2` | 2 | 2 | 2 | 0 | 0 | 0 | `ruler-v1-dd4ea505b5e16...` |
| `gen2-ntl-r6b-20261207-1218` | 2 | 2 | 2 | 0 | 0 | 0 | `ruler-v1-c66db212cf747...` |
| `gen2-quantum-r12-20261206-1841` | 1 | 1 | 1 | 0 | 0 | 0 | `ruler-v1-f2533ec37512e...` |
| `gen2-quantum-r12b-20261206-1951` | 7 | 7 | 7 | 0 | 0 | 0 | `ruler-v1-33fd5abdc582f...` |
| `gen2-quantum-r13-20261207-0048` | 3 | 3 | 3 | 0 | 0 | 0 | `ruler-v1-6b1ff386f4412...` |
| `gen2-quantum-r14-20261207-0331` | 11 | 11 | 11 | 0 | 0 | 0 | `ruler-v1-c3afec8129d8c...` |
| `gen2-quantum-r15b-20261207-1218` | 2 | 2 | 2 | 0 | 0 | 0 | `ruler-v1-53f6bfe49d448...` |
| **Total** | **52** | **52 (100%)** | **42** | **10 (7q+3r)** | **8** | **0** | **9 distinct rulers** |

- **Pair Builder & Anti-Forgery Results**:
  - Total valid same-ruler pairs: **137** (`55` Obstacle + `1` Research r2 + `1` NTL r6b + `21` Q-r12b + `3` Q-r13 + `55` Q-r14 + `1` Q-r15b).
  - Same-`eval_id` self-pairs emitted: **0** (`self_pair_rejected = 3` from PPT duplicate `e-e12def39`).
  - Unscored (`queued`/`running`) rows in pairs: **0** (`unscored_rejected = 465`).
  - `bug_field_join_count`: **0** (computed from real emitted pair `ruler_key_source` audit).
  - Kaggle real disk bundle/entry recomputation across all 6 sealed runs: **12 / 12 seats (100%)**, **11 / 11 submissions (100%)**, **6 / 6 `winner_sha_verified = True`**, **6 / 6 `authoritative_ok = True`**, R14 trajectory divergence detected.
  - Research `valid_submission=False` & root-only receipt blocking verified in unit tests (`allow_l2=False, allow_seat_pair=False, allow_primary_rsi_analysis=False`, pair builder emits 0 pairs); real `insults-r2` verified `status="verified_matched"` (`0.92451`).

---

## 6. Stage B Backlog (Deferred Items Logged per Review)

1. `sidecar.py`: Route source-scan `TransportError` into per-host retryable error handling rather than propagating out of `run_sidecar_archive`.
2. `redactor.py`: Fail-closed on corrupt/unparseable JSONL lines in `dry_run_redact_jsonl_sample` (block/report instead of silently skipping bad lines).
3. `sidecar.py`: Distinguish `missing_parent_done` counts from strictly `job_id`-bound child terminal corroboration counts in `RESCUE_MANIFEST.json`.
4. `receipts.py`: Index Darvin multi-session event caches by `(session_id, event_id)` composite key rather than `event_id` alone inside `_extract_session_event_refs`.
