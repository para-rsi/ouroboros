# RSI Modular Plugin Architecture (Isolated Workspace)

This isolated checkout separates the RSI autonomous research runtime into a thin core plus three pluggable extension slots while keeping `rsi-research-host` as the out-of-process Trusted Host boundary (Linux namespaces, cgroup limits, proxy/key isolation, `ModelBudget`, and independent candidate scoring).

## 1. Three Plugin Slots

### Slot 1: `ControllerPlugin` (`integrations/kaggle-auto/plugins/`)
Owns research/orchestration features previously tangled inside `Controller`:
- `tier_routing` — `director_model` + `executor_tiers` (`standard`/`frontier`) routing.
- `archive_lineage` — `family`, `parent_id`, `children_count`, `candidate_pool` lineage projection.
- `deanchor_inspirations` — `deanchor=true` physical anchor hiding + `inspiration_ids` cross-family mounts.
- `mid_publisher` — async Kaggle MID quota resolution, submission staging, and public LB polling.
- `shared_cache` — run-level `shared-cache` read-only mount + `shared_artifacts` zero-copy publishing.
- `transport_recovery` — transient `429/502/503/504`/truncation/empty-return backoff and non-preemptive retries.

**A/B toggling in `CONFIG.json`**:
- Omitted: all 6 built-in plugins active (100% compatible with existing configs).
- Mapping form: `"plugins": {"deanchor_inspirations": false, "mid_publisher": false, "my_pkg.my_mod:MyPlugin": {"opt": 1}}`.
- Explicit allow-list form: `"plugins": ["archive_lineage", "tier_routing", "transport_recovery"]`.
- **Code + Schema + Prompt triple isolation**: `director_role.md` and `executor_role.md` hold only core role rules; each plugin owns its own `prompt_guidance()` snippet, so disabling a plugin removes its code hooks, JSON schema fields, and role-prompt text together.
- Active plugin names and file SHA256s are frozen in `implementation/PLUGIN_SNAPSHOT.json` and verified on `--resume`.

### Slot 2: `HarnessPlugin` (`integrations/kaggle-auto/harnesses/`)
Select via `CONFIG["native"]["executor"]`:
- `codex` — Codex CLI (Responses API).
- `claude` — Claude Code CLI (Anthropic Messages API).
- `thin_loop` — White-box stdlib-only Python Agent Loop (`harnesses/thin_loop_runtime.py`) running inside the same Host `unshare` namespace + `ModelBudget` gateway, supporting both Responses and Messages protocols, native stdio MCP discovery, strict `submit_final_output`, session persistence/resume, and in-process `LoopMiddleware` plugins (`compaction`, `anti_spin`, `budget_guard`, or external `"module:Class"` middlewares via `native.middlewares`).
- Custom external harness via `"module.path:MyHarnessClass"`.

### Slot 3: `ToolPlugin` (`integrations/kaggle-auto/tool_plugins/`)
Declarative MCP tool bundles loaded by `mcp_binding.py` and `tools.py`:
- Built-ins: `public_research`, `gpu_pool` (incl. `gpu_control wait_seconds`), `threelc`, `mid_feedback`.
- Custom external tool bundles via `CONFIG["mcp"]["tool_plugins"] = ["my_pkg.my_tools:MyToolPlugin"]`.
