# Repository instructions

- Read `CONTRIBUTING.md` before changing skill boundaries or file formats.
- Preserve whole-library installation and progressive loading. The default library contains only rsi-kaggle-ops; general research belongs to the main Agent. Keep the existing loader API for old snapshots and explicit consumers.
- Skill names are namespaced reusable capabilities; task data and experiment history belong outside skill bodies.
- Never install into a user's global runtime as a side effect of development. Use temporary explicit targets for verification.
- System owns trusted scoring, budgets and hidden-test access. Do not describe offline planning exercises as measured performance gains.
- Verify with `python3 scripts/skills.py check` and `python3 -m unittest discover -s tests -v`.
