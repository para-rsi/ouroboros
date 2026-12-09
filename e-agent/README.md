# E Agent (`e-agent`)

Minimal, standalone native **E Agent** (Evaluation Scientist) thin package — symmetric to `Solver`, without multi-stage workflow bureaucracy.

## Design
- **Single-session autonomous scientist**: Outer harness enforces only reverse isolation, protected-lock SHA256 verification, Rule 0 lane boundary, dual triggers, timeout/process-group/cost guardrails, and JSON output contracts.
- **No AGY hardcoding**: Defaults to configurable CLI runner `codex exec --skip-git-repo-check --sandbox workspace-write -` (override via `--agent-cmd` or `E_AGENT_CMD`).
- **Closed-set alert interop**: Shared `ruler_alert.json` strictly keeps the 12 `ruler-alert-v1` contract fields (`ruler_sha256` nullable, `status` only in `{open, proposed, resolved, dismissed}`); consumer runtime/retry state lives in `<workspace_root>/_consumer_state/<alert_id>.json`.
- **Human-only lock activation**: `VNEXT_PROPOSAL.json` and reveal verification reports always enforce `requires_human_signoff: true` and `auto_activate: false`.

## CLI Commands
```bash
# 1) New task v1.0 ruler creation (fresh empty --out-dir required)
python3 -m e_agent init \
  --lane darvin --task word_docx \
  --read-only-path /path/to/pack \
  --protect-lock /path/to/VALIDATION_LOCK.json \
  --out-dir /tmp/e-run-word

# 2) Consume open ruler-alert-v1 alerts from trajectory-ops
python3 -m e_agent consume-alerts \
  --alerts-dir /path/to/alerts \
  --workspace-root /mnt/zt/disk4/e-agent-runs \
  --cooldown-sec 3600 --max-runs 1

# 3) Seal write-once pre-reveal prediction (N must match deduplicated design-seen anchor IDs)
python3 -m e_agent seal-prediction \
  --task enveda --lane kaggle \
  --from-ruler-id enveda-v2 --candidate-ruler-id enveda-v3 \
  --n-anchors 3 --m-tried 1 --direction maximize \
  --predictions fresh_preds.json --design-seen-eval-ids known_3.json \
  --out PRE_REVEAL_PREDICTION.json

# 4) Verify fresh external reveal against sealed SHA256 & predicted_rank
python3 -m e_agent verify-reveal \
  --prediction PRE_REVEAL_PREDICTION.json \
  --expected-sha256 <initial_sealed_sha256> \
  --reveals fresh_reveals.json \
  --out REVEAL_VERIFICATION.json
```

## Guardrails
- **Rule 0**: `lane == "research"` / `"research_dev"` is rejected fail-closed across `init`, `consume-alerts`, `seal-prediction`, and `verify-reveal`; even explicitly declared isolated research arms block all live production roots.
- **Reverse isolation**: Pre/post SHA256 snapshots of all `--protect-lock` files and directories (checked after full process-group termination on timeout) immediately invalidate proposals on modification, addition, or deletion; non-empty `--out-dir` and unbound proposals (`e_run_id` mismatch) are rejected.
- **Pre-reveal integrity**: Write-once `PRE_REVEAL_PREDICTION.json`, `--expected-sha256` anti-reseal verification, `predicted_rank`-based Kendall $\tau$ and concordance, direction-aware collapse checks (`checked == 0` never passes silently), and mechanical `N < 15, M > 3` overfit blocking (`--human-override-overfit` required).
- **Budget guard**: Hard `--timeout-sec` & `--max-runs` plus post-run `total_cost_usd > max_budget_usd` rejection (`budget_enforced_mode: post_run_cost_check_plus_timeout`).
