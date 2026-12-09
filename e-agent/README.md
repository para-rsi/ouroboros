# E Agent (`e-agent`)

Minimal, standalone native **E Agent** (Evaluation Scientist) thin package — symmetric to `Solver`, without multi-stage workflow bureaucracy.

## Design
- **Single-session autonomous scientist**: Outer harness enforces only reverse isolation, protected-lock SHA256 verification, Rule 0 lane boundary, dual triggers, timeout/budget caps, and JSON output contracts.
- **No AGY hardcoding**: Defaults to configurable CLI runner `codex exec --sandbox workspace-write -` (override via `--agent-cmd` or `E_AGENT_CMD`).
- **Human-only lock activation**: `VNEXT_PROPOSAL.json` and reveal verification reports always enforce `requires_human_signoff: true` and `auto_activate: false`.

## CLI Commands
```bash
# 1) New task v1.0 ruler creation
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

# 3) Seal pre-reveal prediction (enforces zero overlap with known anchors + N<15, M>3 overfit guard)
python3 -m e_agent seal-prediction \
  --task enveda --lane kaggle \
  --from-ruler-id enveda-v2 --candidate-ruler-id enveda-v3 \
  --n-anchors 3 --m-tried 1 \
  --predictions fresh_preds.json --known-anchors known_3.json \
  --out PRE_REVEAL_PREDICTION.json

# 4) Verify fresh external reveal against sealed SHA256 prediction
python3 -m e_agent verify-reveal \
  --prediction PRE_REVEAL_PREDICTION.json \
  --reveals fresh_reveals.json \
  --out REVEAL_VERIFICATION.json
```

## Guardrails
- **Rule 0**: `lane == "research"` / `"research_dev"` is rejected fail-closed by default; even an explicitly declared isolated research arm rejects any live production mount.
- **Reverse isolation**: Pre/post SHA256 snapshots of all `--protect-lock` files and directories immediately invalidate any proposal and fail closed on modification, addition, or deletion.
- **Pre-reveal integrity**: `PRE_REVEAL_PREDICTION.json` canonical SHA256 tamper checks, zero-intersection check against known design-time anchors, and `N < 15, M > 3` second-order overfit guard.
