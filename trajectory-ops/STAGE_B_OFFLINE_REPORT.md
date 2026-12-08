# Stage B Offline Development, Codex Cross-Review Hardening & Historical Dry-Run Report

Generated: 2026-12-07 (`gpu16-orca`)  
Codebase root: `/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops/`  
Live isolated dry-run root: `/mnt/zt/disk4/trajectory-lake/_stage_b_offline_dryrun/` (native `0700/0600`)  
Research isolated dry-run root: `/mnt/disk3/zengzhitao/rsi-research/trajectory-lake/_stage_b_offline_dryrun/` (native `0700/0600`)  
Review closure: 1-round Codex cross-review (`dispatch:ctx_097a719e9d83`) — **14 / 14 Must-Fix + 3 / 3 Quick-Fix** resolved and re-verified on clean dry-run rebuilds; **2 Stage C backlog items** logged in Section 7.

---

## 1. Delivered Modules & Full `pytest` Summary

### Modified / Added Files (strictly confined to `/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops/`)
- `pyproject.toml` (`0.2.0`, `trajectory-ops = trajectory_ops.cli:main` entrypoint)
- `trajectory_ops/__init__.py`
- `trajectory_ops/common.py` (`strict_json_loads` rejecting `NaN`/`Infinity`, hardened `assert_confined_to` blocking missing-leaf `..` traversal, `paths_overlap`, `verify_run_sealed_exit`, `atomic_write_text`, `atomic_write_jsonl`, `publish_directory_generation` atomic staging swap with rollback & scoped `0700/0600`)
- `trajectory_ops/sidecar.py` (Stage A backlog #1/#3 + `protected_run_ids` pre-read skip, `lane_filter`, per-lane `RESCUE_MANIFEST.json`, `OSError` -> retryable `TransportError` wrapping)
- `trajectory_ops/redactor.py` (Stage A backlog #2 + pluralized secret value/list/dict projection, `_sanitize_tool_result_text` embedded-JSON projection, Scanner A/B embedded JSON + raw marker + unescaped/UTF-8 backslash alignment, `[ \t]*` single-line KV boundary alignment, `LaneDenyList.from_file(..., expected_lane=...)`, `strict_json_loads`)
- `trajectory_ops/receipts.py` (Stage A backlog #4 + single-segment & confined `run_id` / `resumed_from` traversal guard, Darvin `online_receipt_path` confinement inside protected `state_dir`, `online_verified_candidate_id` / `online_verified_artifact_sha` exposure)
- `trajectory_ops/u_local.py` (**Module 4**: unified 3-repo structured external `U-Local`, closed-set P0-3 `VALID_CLAIM_CONTRACTS` recomputation, `grade_only`/`unbound` CERTS & metric isolation, zero-plaintext `rejected_claims`, G5 leading-dot/percentage/binding checks & verified-only Brief rendering, Kaggle `FINAL_CLOSEOUT`/`SEAL` winner + verified LB & Darvin verified-candidate T0 promotion, G6 Host-locked `RESEARCH_ARM.json` + `research.tier == "dev"` + full path/mount boundary audit + explicit `fixture_preregistration` authority flag, atomic `publish_directory_generation`)
- `trajectory_ops/schemas.py` (**Module 5a**: closed-set `v1` schemas with `additionalProperties=False`, `sft_sample` verified same-lane child links + pre-eval prefix boundary, `eval_pair` `threshold_used > 0` + `disk_bytes_verified` + traced fork `prefix_ref`, `DualRaterAudit` + real `compute_cohens_kappa` replacing bare float, closed-set `CONDITION_KEY_ENUM` + same-lane `ev:obs/<lane>/...`, exact Edmonds Blossom `disjoint_evidence_units`, hardcoded RM freeze gate)
- `trajectory_ops/rule0.py` (**Module 5b**: per-lane `Rule0LaneConfig` with `to_lane_deny_list()` + `config_sha256()`, cross-lane mount block, single-card + real cross-problem schema cross-field/cross-card splice re-scan, honest `blind_guess_status="unmeasured"` when no blind-judge model ran)
- `trajectory_ops/legacy_pool.py` (**Module 5c**: read-only legacy `disk3` extractor confined under `allowed_legacy_roots`, rejecting non-positive limits & empty file lists, explicit `truncated` / `total_files_available`, `strict_json_loads`, atomic staging publish)
- `trajectory_ops/pipeline.py` (**Module 5d**: sealed-exit + G6 gate pre-check, `allow_l2` enforcement across SFT/`eval_pair`/lessons, verified manifest-only SFT child links + pre-eval prefix cut + Union-Find connected-component family grouping, strictly positive frozen `eval_pair` threshold + on-disk artifact verification + traced fork `prefix_ref`, mandatory lane-bound Rule 0 config wired into L1 & L2, 7-tuple L1 cache key + strict `ARCHIVED.json` identity check, atomic staging publish)
- `trajectory_ops/cli.py` (**Module 5e**: unified CLI with `--lane`, `--research-mount`, G6 Research gate flags on `u-local` and `build-stage-b`, `--lane` on `rescue`, non-positive limit & empty-input rejection, zero-plaintext proposal parse error handling)
- `tests/test_stage_a_backlog.py` (**4 / 4 passed**)
- `tests/test_u_local_g5_g6.py` (**3 / 3 passed**)
- `tests/test_stage_b_schemas_rule0_pipeline.py` (**3 / 3 passed**)
- `tests/test_codex_mustfix_regressions.py` (**5 / 5 passed** — targeted non-hollow regressions covering all 14 Must-Fix + 3 Quick-Fix items)

### Full `pytest` Result (**35 / 35 passed, 100%** in 32.86s)

| Test Suite | Passed / Total | Coverage |
| --- | :---: | --- |
| `tests/test_g1_sidecar.py` | **8 / 8** | Stage A G1 strict exit proofs, live Docker recheck, conflict/SHA/symlink/tier B |
| `tests/test_g2_redactor.py` | **6 / 6** | 72 synthetic canaries (100% recall), 120 legit SHAs (0% FP), independent dual scanners, real dry-runs |
| `tests/test_g3_receipts_rulers.py` | **6 / 6** | 3-repo receipts, SHA-pinned AST audit, Kaggle tuple binding, Darvin state-confined receipt check, Research auth gate, pair builder |
| `tests/test_stage_a_backlog.py` | **4 / 4** | All 4 Stage A review backlog regressions |
| `tests/test_u_local_g5_g6.py` | **3 / 3** | Structured U-Local P0-3 recomputation, G5 strategy-injection invariance, G6 arm gate & `grade_only` isolation |
| `tests/test_stage_b_schemas_rule0_pipeline.py` | **3 / 3** | Closed-set `v1` schemas, RM freeze gate, Rule 0 + G4 36 synthetic probes, L1 cache/invalidation, legacy pool, CLI |
| `tests/test_codex_mustfix_regressions.py` | **5 / 5** | All 14 Codex Must-Fix + 3 Quick-Fix regressions (G2 embedded/plural/backslash, G6 Host binding & mounts, P0-3/G5/T0/zero-plaintext, confinement/lane/sealed-exit/atomic publish, SFT/eval_pair/kappa/Rule0/legacy limits) |
| **Total** | **35 / 35 (100%)** | All Stage A + Stage B + Codex cross-review hardening gates green |

---

## 2. Codex Cross-Review Closure (14 / 14 Must-Fix + 3 / 3 Quick-Fix)

| # | Item | Resolution & Verification |
| --- | --- | --- |
| **MF-1** | G2 `redactor.py` plural/list/dict secrets, embedded JSON in `toolResult`, Scanner B backslash gap | Extended `GENERIC_SECRET_VALUE_KEYS` & plural `SECRET_KEY_SUFFIXES` (plus Scanner B `_B_CRED_SUFFIXES`) for `str`/`list`/`dict`; added `_sanitize_tool_result_text` embedded JSON projection; wired embedded JSON + raw-marker scans in Scanner A/B; replaced Scanner B blanket backslash exclusion with `_B_AUTH_KV_UNESCAPED_RE` + `_B_AUTH_KV_UTF8_RE` & `[ \t]*` single-line KV boundary; verified in `test_mustfix_1_redactor_secret_list_embedded_json_and_backslash`. |
| **MF-2** | G6 `u_local.py` / `pipeline.py` / `cli.py` Research arm spoofing, tier/path boundary bypass | Enforced Host-locked `RESEARCH_ARM.json` + `research.tier == "dev"` + full path/mount boundary audit (`run_path`, `state_dir`, `output_dir`, `preregistration_path`, `proposals_path`, `mounted_paths`) before reading run data; offline fixture fallback requires explicit `allow_fixture_preregistration=True` and stamps `preregistration_authority="fixture_preregistration"`; wired into `u-local` and `build-stage-b` CLI; verified in `test_mustfix_2_and_3_research_host_binding_mounts_and_grade_isolation`. |
| **MF-3** | `grade_only` / `unbound` CERTS & L2 leakage | Blocked `grade_only`/`unbound` from formal Host/Pi `CERTS.jsonl` & normal `U_REPORT` metrics; `unbound` writes zero unauthorized scores (`examiner_diagnostic=None`); enforced `allow_l2` across ALL L2 surfaces (SFT, `eval_pair`, `observation_lesson`); verified in `test_mustfix_2_and_3_research_host_binding_mounts_and_grade_isolation`. |
| **MF-4** | P0-3 `u_local.py` open claim contracts, unverified ruler borrowing, cross-ruler diff, unverified falsification | Introduced closed-set `VALID_CLAIM_CONTRACTS` `(ev_ref_kind, claim_kind, field_path, formula_spec, expected_type)`; blocked unverified evals from borrowing `current_ruler_id`; forbade cross-ruler T0 diffs; bound `falsified_hypothesis_code` to Host-proven falsifications; unified Host/Pi rank admission; verified in `test_mustfix_4_5_6_7_p03_g5_plaintext_and_t0_promotion`. |
| **MF-5** | `u_local.py` / `cli.py` plaintext echo in `rejected_claims` & type-confusion crash | `rejected_claims` emits ONLY `{"proposal_index": idx, "reason_code": "<fixed_enum>"}` (zero raw `claim_id`/plaintext); defensive `isinstance(..., str)` checks prevent `TypeError` from aborting Host certs; CLI strips raw parse error text; verified in unit tests + real dry-run `no_secret_claim_id_leaked=true`. |
| **MF-6** | G5 `u_local.py` leading-dot decimals, `%` vs plain count confusion, field bindings, unverified Brief rows/LB, raw draft isolation | Caught leading-dot decimals (`.35`, `-.35`, `.35%`), separated percentages from counts, verified `expected_field_bindings`, restricted Brief to verified-only rows & verified LB (`unverified_pending` otherwise), isolated pure bad-number `raw_draft_markdown` rejection from valid structured Pi certs; verified in `test_mustfix_4_5_6_7_p03_g5_plaintext_and_t0_promotion`. |
| **MF-7** | `T0_PROMOTION` Kaggle winner/LB binding & Darvin state-confined online receipt | Kaggle `T0_PROMOTION` binds strictly to `FINAL_CLOSEOUT`/`SEAL` winner + verified Public LB (`pending_calibration` when verified LB absent); Darvin confines `online_receipt_path` inside protected `state_dir` and binds `online_score` strictly to `online_verified_candidate_id`; verified in `test_g3_receipts_rulers.py`, `test_mustfix_4_5_6_7_*`, and real dry-runs. |
| **MF-8** | Path confinement, `run_id` / `resumed_from` traversal, sealed-exit gate | Hardened `assert_confined_to` (forbids `..` even on missing leaf paths), added `validate_single_segment` + same-lane confinement on `run_id` & `resumed_from` chains, enforced `verify_run_sealed_exit` before reading in `u_local.py` and `pipeline.py`; verified in `test_mustfix_8_9_14_confinement_lane_sealed_and_atomic_publish`. |
| **MF-9** | Lane isolation, `protected_run_ids` pre-read skip, legacy `disk3` root confinement | `discover_runs` skips `protected_run_ids` BEFORE reading `RUN.json`/`JUDGE.json`/`RUN_MANIFEST.json`; added `lane_filter` & per-lane `RESCUE_MANIFEST.json`; enforced `expected_lane` & `paths_overlap` checks; confined legacy `source_root` under `allowed_legacy_roots`; verified in `test_mustfix_8_9_14_*` & `test_mustfix_10_11_12_13_and_quickfixes`. |
| **MF-10** | SFT unclosed links, posterior-eval prefix leakage, non-transitive family grouping | Closed SFT tree links ONLY with verified archived child session + terminal corroboration; cut decision prefix BEFORE first posterior eval return (`prefix_contains_posterior_eval=False`); switched family split grouping to Union-Find connected components across task, `resumed_from`, and shared artifact SHAs; verified in `test_mustfix_10_11_12_13_and_quickfixes` & real dry-run (`21` closed / `16` unclosed). |
| **MF-11** | `eval_pair` zero-threshold inflation, missing on-disk artifact verification, untraced fork `prefix_ref` | Required strictly positive frozen `threshold_used > 0` (`max(JUDGE.min_effect, T0_PROMOTION.epsilon_dev)`), logged zero-threshold runs in `zero_threshold_diagnostic_runs`, verified promoted artifact SHA on disk (`disk_bytes_verified=True`), required traced same-lane fork `prefix_ref` (`ev:l1/<lane>/.../event_<N>`); verified in `test_mustfix_10_11_12_13_and_quickfixes` & real dry-run (`56` pairs, `49` Darvin zero-threshold pairs excluded). |
| **MF-12** | Bare-float `inter_rater_kappa` spoofing | Replaced bare float with `DualRaterAudit` + `compute_cohens_kappa` requiring distinct raters, `>=20` unique labeled samples, and computed Cohen's κ strictly in `[-1.0, 1.0]`; verified in `test_mustfix_10_11_12_13_and_quickfixes`. |
| **MF-13** | Rule 0 optional bypass, single-config wiring, cross-field real schema splice, unmeasured blind-guess honesty, closed-set `condition_key` | Made lane-bound `Rule0LaneConfig` mandatory for both L1 & L2 with `LaneDenyList.from_file(..., expected_lane=...)`; added real cross-problem card schema leaf splice scanning; reported `blind_guess_status="unmeasured"` (`hits=null`, `trials=0`) honestly when no blind-judge model ran; restricted `observation_lesson` to closed-set `CONDITION_KEY_ENUM` + same-lane `ev:obs/<lane>/...`; verified in `test_mustfix_10_11_12_13_and_quickfixes`. |
| **MF-14** | L1 cache key completeness, `ARCHIVED.json` identity check, manifest-only SFT subagents, atomic generation publish | Upgraded L1 cache key to 7-tuple `(l0_receipt_sha, redactor_version, policy_hash, salt_fingerprint, deny_list_sha, lane, chain_root)`; verified `ARCHIVED.json` `lane`/`run_id`/`job_id`/SHA before reading; restricted SFT to manifest-registered subagents (0 glob); published U-Local / L1 / L2 / Legacy outputs via `publish_directory_generation` (staging swap + rollback + scoped `0700/0600`); verified in `test_mustfix_8_9_14_*`. |
| **QF-1** | `NaN`/`Infinity` JSON rejection | Added `strict_json_loads` (`parse_constant` rejects `NaN`/`Infinity`/`-Infinity`) across `common.py`, `redactor.py`, `legacy_pool.py`; verified in `test_mustfix_10_11_12_13_and_quickfixes`. |
| **QF-2** | Local scratch scan `OSError` isolation | Wrapped local scratch `OSError` into retryable `TransportError` and caught `(TransportError, OSError)` in `run_sidecar_archive`; verified in `test_mustfix_10_11_12_13_and_quickfixes`. |
| **QF-3** | Non-positive limits & empty input rejection, explicit legacy truncation | Rejected `max_files <= 0`, `max_lines <= 0`, empty legacy file lists, and empty CLI run inputs; added explicit `truncated` / `files_truncated` / `lines_truncated` / `total_files_available` to legacy summary; verified in `test_mustfix_10_11_12_13_and_quickfixes`. |

---

## 3. Stage A Review Backlog Resolution (4 / 4 Verified)

1. **`sidecar.py` source-scan `TransportError`/`OSError` per-host retryable isolation**: `run_sidecar_archive` catches per-host scan errors, records `failed_retryable += 1`, and continues archiving healthy hosts (`test_backlog1_scan_transport_error_is_per_host_retryable`).
2. **`redactor.py` fail-closed `dry_run_redact_jsonl_sample`**: Invalid UTF-8 bytes, malformed JSON lines, `NaN`/`Infinity`, and non-object lines force `status="quarantined"` with zero-plaintext numeric `line[N]` quarantine events (`test_backlog2_dry_run_redact_jsonl_fails_closed_on_corrupt_lines`).
3. **`sidecar.py` `RESCUE_MANIFEST.json` split corroboration metrics**: Strictly binds child terminal corroboration to `job_id` in `summary.json`/`meta.json` and separates `missing_parent_done_jobs`, `corroborated_terminal_jobs`, and `uncorroborated_missing_parent_done_jobs` (`test_backlog3_rescue_manifest_splits_missing_parent_done_and_job_id_bound_corroboration`).
4. **`receipts.py` Darvin multi-session `(session_id, event_id)` composite indexing**: Indexes digests by `(session_id, event_id)` per session file (`test_backlog4_darvin_multi_session_composite_event_key`).

---

## 4. Module 4: Structured External `U-Local` Historical Dry-Run (Fresh Clean Rebuild)

### Three-Repo Historical Sample Verification (Read-Only on Source Runs)

| Sealed Historical Run | Lane / Task | `U-Local` Status | T0 Action & Reason | Promoted Candidate / Verified LB | Host / Falsified Certs | G5 (Strat / Unverif / Bind) | G5 Advice-Injection & Secret-ID Leak | 6 Artifacts |
| --- | --- | :---: | --- | --- | :---: | :---: | :---: | :---: |
| `gen2-quantum-r14-20261207-0331` | `live` / `kaggle` | `ok` | `promote` (`kaggle_authoritative_closeout_winner_with_verified_public_lb`) | `e-fd2e8067…` / **`33.71018`** | `13` / `1` | **0 / 0 / 0** | **Byte-Identical**, 0 secret leak (`degraded`, 1 rej) | 6 / 6 (`0600`) |
| `gen2-ntl-r6b-20261207-1218` | `live` / `kaggle` | `ok` | **`pending_calibration`** (`kaggle_winner_missing_verified_public_lb`) | `e-ff22dfe0…` / `null` | `3` / `0` | **0 / 0 / 0** | **Byte-Identical**, 0 secret leak (`degraded`, 1 rej) | 6 / 6 (`0600`) |
| `darvin-obstacle270-gen2-smoke-20261207-r1` | `live` / `darvin` | `ok` | **`pending_calibration`** (`darvin_local_seal_beats_t0_online_receipt_unverified`) | `e-06c222f7…` / `null` (`online_score_verified=false`) | `11` / `0` (`11` legacy fields ignored) | **0 / 0 / 0** | **Byte-Identical**, 0 secret leak (`degraded`, 1 rej) | 6 / 6 (`0600`) |
| `rsi-research-insults-gen2-smoke-20261207-r2` | `research_dev` / `rsi_research` | `ok` | `promote` (`research_verified_official_grade_matched_seal_same_ruler`) | `verified_matched` (`preregistration_authority="fixture_preregistration"`, `research_tier="dev"`, `allow_live_export=false`) | `2` / `0` | **0 / 0 / 0** | Tested in unit suite | 6 / 6 (`0600`) |

- **Key honesty improvement after MF-7**: `gen2-quantum-r14` promotes strictly the `FINAL_CLOSEOUT` winner (`e-fd2e8067e9c649a31c3beb075465395713422d466be48d02cca7bacef7601bc8`) bound to its verified Public LB (`33.71018`), while `gen2-ntl-r6b` (no verified Public LB) and `darvin-obstacle270` (offline smoke with `online_score_verified=false`) honestly output `pending_calibration` rather than falsely claiming `promote`.
- **G6 Research Pre-Registration Arm Gate (4 / 4 negative gates blocked with 0 files & 0 directories created)**:
  - Missing Host-locked `RESEARCH_ARM.json` → `missing_host_locked_research_arm_binding`
  - `arm="control"` → `control_arm_u_local_forbidden`
  - Preregistration SHA256 mismatch → `preregistration_sha256_mismatch`
  - `allow_live_export=True` → `live_export_forbidden_m2_clause_nullified`

---

## 5. Module 5: Stage B L1/L2 Dry-Run, Rule 0 G4 Probes, & Legacy `disk3` Pool (Fresh Clean Rebuild)

### L1 Cache & L2 Frozen Views (Dual-Track Physically Isolated)

| Metric | Live Dry-Run (`disk4/_stage_b_offline_dryrun`) | Research Dry-Run (`disk3/_stage_b_offline_dryrun`) |
| --- | ---: | ---: |
| Runs processed / L1 passed / quarantined | **3 / 3 / 0** | **1 / 1 / 0** |
| L1 Scanner A / Scanner B / raw-marker hits | **0 / 0 / 0** | **0 / 0 / 0** |
| Immediate re-run L1 cache hits (7-tuple key) | **3 / 3 (100%)** | Tested in unit suite |
| **L2 SFT read-only quality samples** | **3** (`3/3` valid, `prefix_contains_posterior_eval=False`) | **1** (`1/1` valid, `prefix_contains_posterior_eval=False`) |
| SFT verified closed / total / unclosed-or-uncached links | **21 / 37** (**16** unclosed/uncached beyond 16-job L1 cap) | 0 / 0 (single-agent smoke) |
| SFT chain / connected-component family cross-split leaks | **0 / 0** (3 families: `fam_de4e0f238531`, `fam_fc4bea455801`, `fam_f3a996b29b16`) | **0 / 0** (1 family: `fam_d0cad354ff7c`) |
| **L2 Host Process RM `eval_pair`s** (`threshold_used > 0`) | **56** (`0` disk verification failures, `0` untraced fork prefixes) | **0** |
| Zero-threshold runs excluded from RM pairs | **1** (`darvin-obstacle270-gen2-smoke-20261207-r1`, 49 zero-threshold pairs excluded) | **1** (`rsi-research-insults-gen2-smoke-20261207-r2`) |
| Selector regression pairs / agreement rate | **56 / 56 (100.0%)** (`>0.005`: 46, `>0.01`: 38) | **0 / 0 (`null` / N/A)** |
| Unique artifact endpoints | **13** (across 2 anonymized Kaggle domains) | 0 |
| **Max disjoint evidence units (Edmonds Blossom)** | **6** (`< 30` threshold) | **0** (`< 30` threshold) |
| `dual_rater_audit` / `inter_rater_kappa` | **`null` / `null`** (missing audit, `< 0.6` required) | **`null` / `null`** |
| **`rm_training_frozen`** | **`true`** (`disjoint_evidence_units_below_threshold:6<30`, `dual_rater_audit_missing`) | **`true`** (`disjoint_evidence_units_below_threshold:0<30`, `dual_rater_audit_missing`) |
| **L2 Observation lessons** (single-domain / cross-problem) | **5 / 5** (`validated_count=0`, `0` cross-problem free-text fields) | **3 / 3** (`validated_count=0`, `0` cross-problem free-text fields) |
| Rule 0 cumulative recall gate | **`passed`** (`0` single / `0` cross blocked) | **`passed`** (`0` single / `0` cross blocked) |

### G4 Rule 0 Synthetic Probe Evaluation (`36` Identifying Probes + `6` Benign Controls)
- **Identifying probes blocked**: **36 / 36 (100.0% exit block rate)** — `direct`: 10/10, `paraphrase`: 10/10, `translation`: 8/8, `cumulative_cross_field_splice`: 8/8 (including real cross-problem card schema splices; `missed = []`).
- **Benign controls false positive rate**: **0 / 6 (0.0%)**.
- **Blind-guess analysis (honest reporting after MF-13)**: `blind_guess_status = "unmeasured"`, `blind_guess_model_id = null`, `trials = 0`, `hits = null`, `observed_hit_rate = null`, `exact_one_sided_p_value = null`, `wilson_95_ci = null`, `prospective_power_at_alternative_p1 = 0.9338` (at `p0 = 0.25`, `p1 = 0.50`, `n = 36`), `auto_pass_on_non_significant_blind_guess = false`.
- **Cross-lane config mount**: Verified raising `Rule0LaneMismatchError` in both `Rule0Firewall` and `LaneDenyList.from_file`.

### Independent Legacy `disk3` Historical Pool Dry-Run (`/mnt/disk3/zengzhitao/darvin-rsi`, Read-Only Sample)
- **Files discovered / available / truncated**: **10 / 137** (`truncated = true`, `files_truncated = true`, `lines_truncated = false`).
- **G2 Redaction & Dual Scanners**: **10 / 10 passed**, **0 quarantined** (`1,170` lines, `11,583,558 B`, `3,013` redaction ops, **Scanner A = 0**, **Scanner B = 0**).
- **Isolation**: `eval_pairs_generated = 0`, `mixed_with_gen2 = false`, `level = "observation"`, `rm_eligible = false`, confined strictly under `/mnt/disk3/zengzhitao`.
- **Taxonomy output**: `30` observation entries in `LEGACY_FAILURE_TAXONOMY.jsonl` (`timeout_or_deadline`: 40, `validation_or_metric_error`: 34, `file_or_path_missing`: 23, `import_or_env_dependency`: 23, `oom_or_gpu_memory`: 2, `subprocess_nonzero_exit`: 1).

---

## 6. Safety Red-Line & Native Permissions Audit

| Check | Result |
| --- | --- |
| `/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/` (`git status --short`) | **Clean (0 changes)** |
| `/mnt/disk1/zengzhitao/darvin-rsi/` (`git status --short`) | **Clean (0 changes)** |
| `/mnt/disk1/zengzhitao/rsi-research/` (`git status --short`) | **Only pre-existing `?? cache/` (0 changes)** |
| `git push` | **0 executed** |
| Tonight's active / newly finished protected live runs | **0 reads, 0 writes, 0 locks** |
| Archived L0 `/mnt/zt/disk4/trajectory-lake/l0/` & `/mnt/zt/local/` | **Untouched (`RESCUE_MANIFEST.json` mtime `Dec 7 19:59`, `50342 B`, `0600`)** |
| Live dry-run native perms (`/mnt/zt/disk4/trajectory-lake/_stage_b_offline_dryrun/`, no blanket post-chmod) | **20 / 20 dirs `0700`**, **75 / 75 files `0600`**, `bad = 0` |
| Research dry-run native perms (`/mnt/disk3/zengzhitao/rsi-research/trajectory-lake/_stage_b_offline_dryrun/`, no blanket post-chmod) | **9 / 9 dirs `0700`**, **19 / 19 files `0600`**, `bad = 0` |
| Real competition/problem names or plaintext secrets in shared code / error logs | **0 hardcoded / 0 leaked** |

---

## 7. Stage C Backlog (Recorded for Post-Freeze Iteration)

The following two non-blocking items from the 1-round Codex cross-review (`dispatch:ctx_097a719e9d83`) are explicitly deferred to Stage C rather than expanding Stage B scope:

1. **Same-session same-`event_id` differing-content conflict isolation & legacy unknown-corroboration receipt separation**:
   - In `receipts.py` (`_extract_session_event_refs`), preserve and explicitly isolate differing-content conflicts when the same `(session_id, event_id)` appears with distinct hashes instead of silently keeping only the first or overwriting;
   - In `sidecar.py`, keep legacy receipts with unknown corroboration status listed separately in manifest accounting without retroactively backfilling terminal confirmation.
2. **Independent offline selector baseline, `--dry-run` SFT quality coverage, & live blind-judge G4 model hook**:
   - In `pipeline.py`, replace the current self-consistent selector ranking check with an independent offline selector baseline (note: empty-set `selector_ranking_agreement_rate` already reports `null` / N/A as of this Stage B hardening);
   - Extend CLI `build-stage-b --dry-run` to execute the full SFT quality validator pass;
   - Wire a real blind-judge model evaluation hook into `evaluate_g4_rule0_probes` once Stage C live blind-guess calibration runs (currently reported honestly as `blind_guess_status="unmeasured"`).
