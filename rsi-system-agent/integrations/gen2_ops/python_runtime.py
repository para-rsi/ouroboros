"""Locate an approved virtual environment's actual base Python."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class PythonRuntime:
    executable: Path
    prefix: Path
    implementation: str
    version: str
    machine: str

    @classmethod
    def inspect(cls, python):
        source = (
            'import json, platform, sys; '
            'print(json.dumps([sys._base_executable, sys.base_prefix, '
            'sys.implementation.name, platform.python_version(), platform.machine()]))'
        )
        try:
            output = subprocess.check_output([str(python), '-I', '-S', '-B', '-c', source],
                                             stderr=subprocess.DEVNULL, timeout=5)
            exe, prefix, implementation, version, machine = json.loads(output)
            return cls(Path(exe).resolve(strict=True), Path(prefix).resolve(strict=True),
                       implementation, version, machine)
        except (OSError, ValueError, subprocess.SubprocessError):
            raise ValueError('Unable to locate the approved Python base interpreter') from None

    def site_packages(self, venv):
        major, minor, *_ = self.version.split('.')
        return venv / 'lib' / f'python{major}.{minor}' / 'site-packages'


BASE_VENV_MARKER = '.gen2-base-venv'
