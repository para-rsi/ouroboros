"""Locate an approved virtual environment's actual base Python."""
from dataclasses import dataclass
import json, subprocess
from pathlib import Path
BASE_VENV_MARKER = ".gen2-base-venv"
@dataclass(frozen=True)
class PythonRuntime:
    executable: Path
    prefix: Path
    implementation: str
    version: str
    machine: str
    @classmethod
    def inspect(cls, python):
        code = "import json, platform, sys\nprint(json.dumps([sys._base_executable, sys.base_prefix, sys.implementation.name, platform.python_version(), platform.machine()]))"
        try:
            exe, pfx, impl, ver, mach = json.loads(subprocess.check_output([str(python), "-I", "-S", "-B", "-c", code], stderr=subprocess.DEVNULL, timeout=5))
            return cls(Path(exe).resolve(strict=True), Path(pfx).resolve(strict=True), impl, ver, mach)
        except (OSError, ValueError, subprocess.SubprocessError):
            raise ValueError("Unable to locate approved Python base interpreter") from None
    site_packages = lambda self, venv: venv / "lib" / f"python{'.'.join(self.version.split('.')[:2])}" / "site-packages"
