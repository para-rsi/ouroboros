"""Freeze container Python environment and generate reproduce.sh."""
from pathlib import Path
import subprocess
from ._host import atomic_text

EXTRA_REQ_REL = "work/extra_requirements.txt"
CONTAINER_FREEZE_PY = "import importlib.metadata as m, json, sys\npkgs = sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions() if d.metadata.get('Name'))\nprint(json.dumps({'python': sys.version.split()[0], 'packages': pkgs}))\n"
def freeze_in_container(docker, container_id: str, out_dir: Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = docker.exec(container_id, ["python3", "-c", CONTAINER_FREEZE_PY])
    stdout = res.stdout if isinstance(res, subprocess.CompletedProcess) else str(res)
    atomic_text(out / "env_freeze.json", stdout.strip() + "\n", mode=0o644)
    return {"ok": True, "path": str(out / "env_freeze.json")}
def write_reproduce_shell(run_dir: Path, private_dir: Path | None = None, *, best_candidate=None) -> Path:
    rd, extra = Path(run_dir), Path(run_dir) / EXTRA_REQ_REL
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", 'cd "$(dirname "$0")/work"', *(["pip install --no-deps -r extra_requirements.txt"] if extra.is_file() and extra.read_text(encoding="utf-8").strip() else []), *([f"# best_candidate: {best_candidate['id']} dev_score={best_candidate.get('dev_score')}"] if isinstance(best_candidate, dict) and best_candidate.get("id") else []), "python3 train.py"]
    atomic_text(p := rd / "reproduce.sh", "\n".join(lines) + "\n", mode=0o755)
    return p
