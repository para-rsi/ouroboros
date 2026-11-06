# Research host source

This directory owns the migrated working host implementations, method packages and tests. Run its Python commands from this source checkout and use its independent pyproject/environment. The parent repository and workspace rules still apply.

- Keep existing root request/response, frozen-delivery and budget semantics. Research decisions remain in P/M/U Markdown.
- Runtime ledgers, jobs, data, models, generated memories and credentials stay local. init only creates missing empty ledgers and must preserve an existing deployment.
- Imports and code entrypoints must resolve within this checkout. Machine executables, dataset/dependency stores, GPU hosts and 3LC setup are explicit deployment configuration, not implicit dependencies on the original experiment tree.
- Validate local behavior and source relocation with `python -m unittest discover -s tests -v`. Namespace execution requires supported Linux user namespaces; a runner that forbids them may skip only that explicit integration test.
- Model calls, GPU work, external uploads/submissions and remote deployments follow the current user's task authorization and original run budgets. A code migration or local test does not launch the old experiments.
