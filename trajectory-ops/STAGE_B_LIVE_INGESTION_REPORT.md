# Stage B Batch 1 Official Live Ingestion Acceptance Report

Generated: 2026-12-07 23:50 CST (`gpu16-orca`)  
Codebase root: `/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops/`  
Official live output root: `/mnt/zt/disk4/trajectory-lake/stage_b/` (native `0700/0600`)  
Private live Rule 0 config: `/mnt/zt/disk4/trajectory-lake/config/rule0_live.json` (`0600`, `lane="live"`, `sha256=ea55b9194c547d876fa0ac5f857e08f275d3e24ac8c215ac60842f23558d635e`)  
L0 live subagent archive: `/mnt/zt/disk4/trajectory-lake/l0/subagents/live/` + `RESCUE_MANIFEST_live.json` (`0600`)

---

## 1. Executive Summary

- **Strictly sealed live runs ingested**: **12 / 12** (all 7 existing sealed runs + **5 newly sealed runs tonight**, including `gen2-ntl-r6e-gpu03-20261207-1656` and `gen2-quantum-r16b-gpu81-20261207-1656` which exited and wrote complete 3-piece sealing receipts with `writer_exited_at` and `box_stopped=true` before ingestion).
- **L0 Subagent Rescue (G1)**: **73 newly archived Tier-A SHA-verified subagent jobs** tonight (`16` Darvin + `57` Kaggle; original 105 historical L0 jobs preserved untouched -> **178 total L0 live jobs** on disk; 147 jobs across the 12 sealed runs, 114/114 corroborated terminal, 0 uncorroborated, 0 errors, `2,755,302,272 B`).
- **Structured `U-Local` (G5)**: **12 / 12 `status="ok"`**, **0 / 0 / 0** G5 hits (strategy words / unverified numbers / field-binding mismatches) across every run; 5 runs cleanly `promote` with verified Public LB, 6 runs honestly mark `pending_calibration` (no verified Public LB / online receipt), 1 run marks `keep_t0`.
- **L1 Redacted Standard View (G2)**: **12 / 12 passed, 0 quarantined**, **53,956 redacted lines**, **202,678,818 bytes (202.7 MB)** covering `11,250` parent records + all `147` subagent sessions, **0 Scanner A hits / 0 Scanner B hits / 0 raw-marker hits**.
- **L2 Frozen Views & RM Freeze Gate**:
  - SFT quality sample: **12 / 12 valid**, **147 / 153** verified closed parent-child links (`prefix_contains_posterior_eval=False`), **5 Union-Find families**, **0 chain / 0 family cross-split leaks**.
  - Host `eval_pair`: **85** valid strictly-positive-threshold pairs (`0` disk verification failures, `0` untraced fork prefixes), **4** zero-threshold Darvin runs honestly excluded in `zero_threshold_diagnostic_runs`, **30** unique artifact endpoints across **2** domains, exact Edmonds Blossom **13 disjoint evidence units** (`< 30`), `dual_rater_audit = null`, **`rm_training_frozen = true`**.
  - Observation lessons & Rule 0: **16** single-domain / **16** cross-problem cards, `validated_count = 0`, `cross_problem_free_text_fields = 0`, `0` single / `0` cross Rule 0 blocks, `cumulative_cross_check_status = "passed"`.
- **Legacy `disk3/darvin-rsi` Historical Pool (Full Un-Truncated Scan)**: **137 / 137 files passed G2 redaction**, **0 quarantined**, `truncated = false`, **37,646 lines**, **169,049,201 bytes (169.0 MB)**, **89,586** redaction ops, **0 Scanner A / 0 Scanner B hits**, **585** observation taxonomy entries, `eval_pairs_generated = 0`, `mixed_with_gen2 = false`.
- **Unit & Regression Suite**: **37 / 37 `pytest` passed (100%)** in 33.52s after strict fail-closed real-data Stage 2 redactor & Darvin schema hardening (ZERO relaxation of any P0 / G1–G6 gate).
- **Research Track (`rsi-research`)**: Strictly untouched and physically isolated per G6 gate (awaiting production pre-registered `RESEARCH_ARM.json` lock before independent research-lake publication; 0 bytes mixed into `disk4`).

---

## 2. Ingested Strictly-Sealed Live Runs (12 / 12 Per-Run Table)

All 12 runs satisfied `box_stopped == True`, finite positive `writer_exited_at`, zero active host processes/containers, and complete sealing receipts (Kaggle: `SEAL.json` + `FINAL_CLOSEOUT.json` + `DELIVERY.json` in root & `state/host/`; Darvin: `RESULT.json` + `FINAL_SELECTION_RECEIPT.json`).

| # | Run ID | Batch / Host | Task / Metric | `U-Local` T0 Action | Prior T0 Dev -> Cand Dev (Verified LB) | Evals Ver/Tot (Elig) | Host / Falsified Certs | G5 Hits (S/U/B) | L0 Subagents | L1 Lines / Bytes (A/B) | Union-Find Family |
| :---: | --- | --- | --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| 1 | `gen2-quantum-r12-20261206-1841` | Existing / `gpu16` | `kaggle` / `google_quantum_ai_metric` | `pending_calibration` | `33.6094 -> 33.6097` (`null`) | `1/1 (1)` | `2 / 0` | `0/0/0` | `5` | `1,014` / `2.82 MB` (`0/0`) | `fam_fc868ffc4f3c` |
| 2 | `gen2-quantum-r12b-20261206-1951` | Existing / `gpu16` | `kaggle` / `google_quantum_ai_metric` | **`promote`** | `33.6094 -> 33.6495` (**`33.66662`**) | `7/7 (7)` | `11 / 3` | `0/0/0` | `8` | `6,396` / `20.96 MB` (`0/0`) | `fam_fc868ffc4f3c` |
| 3 | `gen2-quantum-r13-20261207-0048` | Existing / `gpu03` | `kaggle` / `google_quantum_ai_metric` | **`promote`** | `33.6504 -> 33.6571` (**`33.67422`**) | `3/3 (3)` | `4 / 0` | `0/0/0` | `15` | `4,516` / `15.63 MB` (`0/0`) | `fam_fc868ffc4f3c` |
| 4 | `gen2-quantum-r14-20261207-0331` | Existing / `gpu81` | `kaggle` / `google_quantum_ai_metric` | **`promote`** | `33.6571 -> 33.6931` (**`33.71018`**) | `11/11 (11)` | `13 / 1` | `0/0/0` | `32` | `12,318` / `51.66 MB` (`0/0`) | `fam_fc868ffc4f3c` |
| 5 | `gen2-quantum-r15b-20261207-1218` | Existing / `gpu81` | `kaggle` / `google_quantum_ai_metric` | **`promote`** | `33.6948 -> 33.6957` (**`33.71282`**) | `2/2 (2)` | `3 / 0` | `0/0/0` | `9` | `2,461` / `8.63 MB` (`0/0`) | `fam_fc868ffc4f3c` |
| 6 | `gen2-quantum-r16b-gpu81-20261207-1656` | **New Tonight** / `gpu81` | `kaggle` / `google_quantum_ai_metric` | **`promote`** | `33.6957 -> 33.7131` (**`33.66177`**) | `3/3 (3)` | `4 / 0` | `0/0/0` | **`29` (new)** | `10,315` / `41.22 MB` (`0/0`) | `fam_fc868ffc4f3c` |
| 7 | `gen2-ntl-r6b-20261207-1218` | Existing / `gpu81` | `kaggle` / `official_balanced_accuracy` | `pending_calibration` | `0.6908 -> 0.7250` (`null`) | `2/2 (2)` | `3 / 0` | `0/0/0` | `5` | `1,186` / `3.35 MB` (`0/0`) | `fam_c5319b861b8b` |
| 8 | `gen2-ntl-r6e-gpu03-20261207-1656` | **New Tonight** / `gpu03` | `kaggle` / `official_balanced_accuracy` | `pending_calibration` | `0.6908 -> 0.7402` (`null`) | `2/2 (2)` | `3 / 0` | `0/0/0` | **`28` (new)** | `9,118` / `33.31 MB` (`0/0`) | `fam_c5319b861b8b` |
| 9 | `darvin-obstacle270-gen2-smoke-20261207-r1` | Existing / `gpu16` | `darvin` / `dev_obstacle_f1_1m` | `pending_calibration` | `null -> 77.1930` (`null`, 0-thresh) | `11/11 (11)` | `11 / 0` | `0/0/0` | `0` | `40` / `0.07 MB` (`0/0`) | `fam_f3a996b29b16` |
| 10 | `darvin-ppt322-gen2-v011-20261207-r1-resume3` | **New Tonight** / `gpu16` | `darvin` / `case_mean_score` | `pending_calibration` | `0.3750 -> 0.4625` (`null`, 0-thresh) | `15/15 (15)` | `20 / 4` | `0/0/0` | `0` | `852` / `4.36 MB` (`0/0`) | `fam_849b8080568c` |
| 11 | `darvin-ppt322-office-k3ds-gen2-v011-20261207-r1` | **New Tonight** / `gpu16` | `darvin` / `case_mean_score` | `keep_t0` | `0.4625 -> null` (`route_mismatch`) | `1/1 (0)` | `1 / 0` | `0/0/0` | **`5` (new)** | `238` / `1.08 MB` (`0/0`) | `fam_849b8080568c` |
| 12 | `darvin-word-delivery-gen2-v011-20261207-r3` | **New Tonight** / `gpu16` | `darvin` / `case_mean_score` | `pending_calibration` | `0.4286 -> 0.7768` (`null`, 0-thresh) | `15/15 (13)` | `14 / 0` | `0/0/0` | **`11` (new)** | `5,502` / `19.59 MB` (`0/0`) | `fam_87cb2a13f48d` |

*Notes*:
- `darvin-word-delivery-gen2-v011-20261207-r3` contains `HOLDOUT3_PUBLIC_RECEIPT.json`, which explicitly states `"is_online_score": false, "online_submitted": false` (local proxy holdout only); `U-Local` faithfully kept `online_score_verified = false` and set `t0_action = "pending_calibration"`.
- None of the 12 runs contained a `FINISH_ANCHOR.json` (`finish_anchor_diagnostic_written = false` for all 12).

---

## 3. Protected / Excluded Runs (0 Reads, 0 Writes, 0 Locks)

| Category | Run IDs | Reason Excluded / Protected |
| --- | --- | --- |
| **Unsealed Tonight / Active At Start (2)** | `gen2-enveda-r1-gpu81-20261207-1722`, `darvin-ppt322-office-k3ds-gen2-v011-20261207-r2` | Active host procs at start, `phase="starting"`, `writer_exited_at=None`; passed to `--protect-run-id`, 0 touches (leave for Batch 2 once sealed). Also observed newly spawned local container `gen2-word-dr-2938110-1796658567` at 23:50 CST — untouched. |
| **Unsealed Historical / Interrupted (11)** | `20261206T0531Z-gpu52-gen2thin-1h-sub-r2`, `darvin-ppt322-gen2-v011-20261207-r1`, `darvin-ppt322-gen2-v011-20261207-r1-resume1`, `darvin-ppt322-gen2-v011-20261207-r1-resume2`, `darvin-word-coldstart-gen2-v011-20261207-r2`, `darvin-word-docx-dev-gen2-v011-20261207-r1`, `gen2-ntl-r6-20261207-1039`, `gen2-ntl-r6c-20261207-1339`, `gen2-ntl-r6d-20261207-1544`, `gen2-quantum-r15-20261207-1042`, `gen2-quantum-r16-20261207-1544` | `phase != "sealed"` and/or `writer_exited_at=None` / missing sealing receipts; strictly protected via `--protect-run-id` (earlier Stage A L0 archives preserved untouched). |
| **Legacy Replay / Fixture Runs (5)** | `20261206T0512Z-gpu52-gen2thin-1h-sub`, `20261206T0543Z-gpu52-gen2thin-1h-sub-r3`, `20261206T0706Z-gpu52-gen2thin-1h-astra-sol`, `20261206T0712Z-gpu81-gen2thin-1h-astra-sol`, `gen2-batch2-traffic-fixture-r1` | Non-production replay/traffic-flow fixtures; protected via `--protect-run-id`. |
| **Research Track (`research_dev`, 2)** | `rsi-research-insults-gen2-smoke-20261207-r1`, `rsi-research-insults-gen2-smoke-20261207-r2` | Physically isolated from `live` lake; awaiting production pre-registered `RESEARCH_ARM.json` lock per G6 gate before independent research-lake publication. |

---

## 4. Real-Data Fail-Closed Hardening Applied During Ingestion (`trajectory-ops/` Only)

During initial live ingestion, our fail-closed dual scanners and `JUDGE.json` parser surfaced real-world edge cases on the newly sealed runs and full 137-file legacy `disk3` corpus. All were fixed strictly inside `/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops/` **without relaxing any P0 / G1–G6 gate or Scanner A/B rule**, with regression tests added (**37 / 37 `pytest` passed in 33.52s**):

1. **Single task-named Darvin `JUDGE.json` section (`common.py`, `receipts.py`, `u_local.py`, `pipeline.py`)**: `darvin-word-delivery-gen2-v011-20261207-r3/JUDGE.json` stores its task configuration under a single custom task key rather than `"darvin"`. Added `extract_darvin_judge_config()` (resolves `"darvin"` or a uniquely present non-meta dict section, fails closed to `{}` on ambiguity, zero hardcoded problem names), restoring `metric="case_mean_score"` and proper anonymized `domain_id` (`test_darvin_task_named_judge_section_fail_closed`).
2. **Stage 2 Redactor Real-World Hardening (`redactor.py`, ZERO Scanner A/B relaxation)**: Initial ingestion quarantined 3 L1 runs (`r12b`, `r13`, `darvin-word-delivery-r3`) and 29 legacy rollouts with zero false escapes. Zero-plaintext diagnosis of `quarantine_events` identified 4 genuine Stage 2 redaction gaps:
   - URL-encoded deny-list terms (`?q=...%20...`, caught by Scanner B `url_decoded_stream` on `r13`) → added URL-decoded token redaction inside `LaneDenyList.redact()`;
   - Post-placeholder boundary convergence exposing email-shaped math expressions (`[REDACTED_...]+x@op.dag`, caught by Scanner A/B on `r12b`) → added post-deny-list `_EMAIL_STEP2_RE` convergence pass in `redact_string()`;
   - Literal opaque/metadata JSON markers inside raw strings (`"thinkingSignature"`, `"runtime_workspace_roots"`, etc., caught on `darvin-word-delivery-r3` subagent & 2 legacy rollouts) → added Stage 2 `embedded_opaque_json_marker` pattern;
   - Multi-level nested JSON-in-JSON strings in legacy Codex rollouts (caught by Scanner A `.embedded.entry[...]` on 27 legacy rollouts) → added bounded recursive embedded JSON projection (`embed_depth < 3`) in `_project_value()`.
   - Re-running ingestion after these 4 Stage 2 fixes lifted L1 to **12 / 12 passed (0 quarantined, 0/0 Scanner A/B hits)** and legacy `disk3` to **137 / 137 passed (0 quarantined, 0/0 Scanner A/B hits)** (`test_real_data_stage2_redactor_hardening`).
3. **Full subagent L1 coverage (`pipeline.py`, `cli.py`)**: Added `--max-subagent-jobs` (default 64, validated `> 0`; invoked with `100`) so runs with >16 subagents (`r14`: 32, `r16b`: 29, `ntl-r6e`: 28) redact and close all **147** archived L0 subagents into L1 and L2 SFT.
4. **Lane-suffixed L0 manifest (`sidecar.py`) & zero problem names in comments (`rulers.py`)**: Emitted `RESCUE_MANIFEST_live.json` (`0600`) alongside `RESCUE_MANIFEST.json`, and replaced two real script filename comments in `rulers.py` with generic labels (`audited_host_eval_script_A/B`).

---

## 5. Full Stage B L0 / L1 / L2 & Legacy `disk3` Pool Real Metrics

### A. L0 Subagent Rescue & L1 Redacted Standard View
| Metric | Measured Value |
| --- | ---: |
| L0 verified roots / roots with subagents (`RESCUE_MANIFEST_live.json`) | **12 / 10** |
| L0 jobs across 12 sealed runs (**newly archived tonight** / already archived) | **147** (**73 new**: 16 Darvin + 57 Kaggle / 74 existing) |
| Total L0 live jobs preserved on disk (incl. 31 Stage A historical jobs) | **178** (0 conflicts, 0 errors, `2,755,302,272 B` across 147 sealed jobs) |
| L0 Tier A / Tier B / incomplete / SHA-verified | **147 / 0 / 0 / 147** (`114/114` corroborated terminal) |
| **L1 runs processed / passed / quarantined** | **12 / 12 / 0** (`9` cache hits on rebuild) |
| **L1 total redacted lines / bytes** | **53,956 lines** / **202,678,818 bytes (202.7 MB)** (`11,250` parent + `147` subagent sessions) |
| **L1 Scanner A / Scanner B / raw-marker hits** | **0 / 0 / 0** |

### B. L2 Frozen Views (`sft_samples`, `eval_pairs`, `RM_FREEZE_STATUS`, `observation_lessons`)
| Metric | Measured Value |
| --- | ---: |
| **L2 SFT quality samples (`sft_samples.jsonl`)** | **12 / 12 valid** (`ok = true`, `prefix_contains_posterior_eval = False`) |
| SFT verified closed / total / unclosed-or-uncached tree links | **147 / 153** (`6` unclosed starts from prior unsealed segment / stopped jobs) |
| SFT Union-Find families / chain leaks / family split leaks | **5 families** / **0 / 0** |
| **L2 Host Process RM `eval_pair`s (`threshold_used > 0`)** | **85** (`0` invalid, `0` disk verification failures, `0` untraced fork prefixes) |
| Zero-threshold diagnostic runs excluded from RM pairs (**4 runs**) | `darvin-obstacle270-gen2-smoke-20261207-r1`, `darvin-ppt322-gen2-v011-20261207-r1-resume3`, `darvin-ppt322-office-k3ds-gen2-v011-20261207-r1`, `darvin-word-delivery-gen2-v011-20261207-r3` (`JUDGE.json` has no positive `min_effect`) |
| Selector regression pairs / agreement rate | **85 / 85 (100.0%)** (`delta > 0.005`: 68, `delta > 0.01`: 59) |
| Unique artifact endpoints / heterogeneous domains | **30** endpoints across **2** anonymized domains (`dom_kaggle_b55848b5a293`, `dom_kaggle_e5c9c2d5d2d5`) |
| **Edmonds Blossom max disjoint evidence units** | **13** (`< 30` minimum required) |
| `dual_rater_audit` / `inter_rater_kappa` | **`null` / `null`** (missing audit, `< 0.6` required) |
| **`rm_training_frozen` (`RM_FREEZE_STATUS.json`)** | **`true`** (`["disjoint_evidence_units_below_threshold:13<30", "dual_rater_audit_missing"]`) |
| **L2 Observation lessons** (single-domain / cross-problem) | **16 / 16** (`validated_count = 0`, `cross_problem_free_text_fields = 0`) |
| Rule 0 blocks (single / cross) & cumulative recall gate | **0 / 0** / **`passed`** |

### C. Independent Legacy `disk3/darvin-rsi` Historical Pool (Full Un-Truncated 137 Files)
| Metric | Measured Value |
| --- | ---: |
| Files available / discovered / truncated | **137 / 137** (`truncated = false`, `files_truncated = false`, `lines_truncated = false`) |
| **Files passed G2 redaction / quarantined** | **137 / 0** |
| Total input lines / bytes / redaction operations | **37,646 lines** / **169,049,201 bytes (169.0 MB)** / **89,586 ops** |
| **Dual scanner hits (Scanner A / Scanner B)** | **0 / 0** |
| Isolation (`eval_pairs_generated` / `mixed_with_gen2`) | **0** / **`false`** (`level = "observation"`, `rm_eligible = false`) |
| Observation taxonomy entries (`LEGACY_FAILURE_TAXONOMY.jsonl`) | **585 entries** |

**Top Failure / Pitfall Pattern Distribution (Full 137-File Legacy Corpus)**:
1. `validation_or_metric_error` (`cv_split_or_metric_computation_error`): **1,866**
2. `timeout_or_deadline` (`command_or_eval_timeout`): **1,271**
3. `file_or_path_missing` (`missing_artifact_or_dataset_path`): **694**
4. `subprocess_nonzero_exit` (`shell_or_script_nonzero_exit`): **353**
5. `import_or_env_dependency` (`missing_python_module_or_binary`): **328**
6. `schema_or_format_error` (`submission_or_json_schema_mismatch`): **308**
7. `network_or_proxy_error` (`network_dns_or_proxy_failure`): **121**
8. `oom_or_gpu_memory` (`cuda_or_host_oom`): **7**

---

## 6. Safety Red-Line & Native Permissions Final Audit

| Check | Result |
| --- | --- |
| `/mnt/zt/disk4/trajectory-lake/stage_b/` native perms | **41 / 41 dirs `0700`**, **254 / 254 files `0600`**, `bad = 0` |
| `/mnt/zt/disk4/trajectory-lake/config/` native perms | **1 / 1 dir `0700`**, **1 / 1 file `0600`**, `bad = 0` |
| `/mnt/zt/disk4/trajectory-lake/l0/subagents/RESCUE_MANIFEST_live.json` | **`0600`**, `lane = "live"`, `contains rsi-research = False` |
| `/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/` (`git status --short`) | **Clean (0 changes)** |
| `/mnt/disk1/zengzhitao/darvin-rsi/` (`git status --short`) | **Clean (0 changes)** |
| `/mnt/disk1/zengzhitao/rsi-research/` (`git status --short`) | **Only pre-existing `?? cache/` (0 changes)** |
| `git push` executed | **0** |
| Source `/mnt/zt/local/` scratches & prior 105 L0 jobs | **100% preserved untouched** |
| Zero `rsi-research` / `research_dev` leakage in `disk4` live outputs & config | **Verified `False` across `rule0_live.json`, `RESCUE_MANIFEST_live.json`, `STAGE_B_SUMMARY.json`, `observation_lessons_cross_problem.jsonl`** |
| Shared code (`/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops/trajectory_ops/*.py`) real problem names | **0 hits (`[]`)** |
| Full `pytest -v` | **37 / 37 passed (100%)** in 33.52s |

---

## 7. One-Command Incremental Follow-Up Recipe (For Batch 2 Once Remaining Runs Seal)

Once `gen2-enveda-r1-gpu81-20261207-1722`, `darvin-ppt322-office-k3ds-gen2-v011-20261207-r2`, or any new `gen2-word-*` runs finish with `box_stopped=True`, valid `writer_exited_at`, zero active processes/containers, and full sealing receipts:

```bash
cd /mnt/disk1/zengzhitao/rsi-lab/trajectory-ops

# 1. Incremental low-priority G1 subagent rescue (pass ALL still-running or unsealed run IDs to --protect-run-id)
PYTHONPATH=. python3 -m trajectory_ops.cli rescue \
  --lane live --bwlimit 50000 \
  --protect-run-id <any_running_or_unsealed_run_id>

# 2. Structured U-Local for each newly sealed run_id
for RID in <new_sealed_run_id_1> <new_sealed_run_id_2>; do
  PYTHONPATH=. python3 -m trajectory_ops.cli u-local \
    --lane live --run-id "$RID" \
    --output-dir "/mnt/zt/disk4/trajectory-lake/stage_b/u_local/$RID"
done

# 3. Incremental Stage B rebuild (existing 12 runs hit L1 cache in ~0s; appends new runs + refreshes L2 atomically)
ionice -c3 nice -n 15 env PYTHONPATH=. python3 -m trajectory_ops.cli build-stage-b \
  --lane live \
  --output-root /mnt/zt/disk4/trajectory-lake/stage_b \
  --l0-subagents-root /mnt/zt/disk4/trajectory-lake/l0/subagents \
  --u-local-root /mnt/zt/disk4/trajectory-lake/stage_b/u_local \
  --rule0-config /mnt/zt/disk4/trajectory-lake/config/rule0_live.json \
  --lane-salt stage-b-live-batch1-20261207 \
  --max-subagent-jobs 100 \
  --run-id gen2-quantum-r12-20261206-1841 \
  --run-id gen2-quantum-r12b-20261206-1951 \
  --run-id gen2-quantum-r13-20261207-0048 \
  --run-id gen2-quantum-r14-20261207-0331 \
  --run-id gen2-quantum-r15b-20261207-1218 \
  --run-id gen2-quantum-r16b-gpu81-20261207-1656 \
  --run-id gen2-ntl-r6b-20261207-1218 \
  --run-id gen2-ntl-r6e-gpu03-20261207-1656 \
  --run-id darvin-obstacle270-gen2-smoke-20261207-r1 \
  --run-id darvin-ppt322-gen2-v011-20261207-r1-resume3 \
  --run-id darvin-ppt322-office-k3ds-gen2-v011-20261207-r1 \
  --run-id darvin-word-delivery-gen2-v011-20261207-r3 \
  --run-id <new_sealed_run_id_1> \
  --run-id <new_sealed_run_id_2>
```
