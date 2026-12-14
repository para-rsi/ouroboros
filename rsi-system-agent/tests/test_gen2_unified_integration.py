"""Architectural boundary test ensuring Gen2 packages never load legacy director modules."""
import ast
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]


def test_gen2_imports_do_not_load_legacy_director(tmp_path):
    for package_dir in ('gen2_harness', 'gen2_ops'):
        for source in (REPO / 'integrations' / package_dir).glob('*.py'):
            for node in ast.walk(ast.parse(source.read_text())):
                names = ([alias.name for alias in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else [])
                if isinstance(node, ast.ImportFrom):
                    names.append(node.module or '')
                for name in names:
                    tail = name.rsplit('.', 1)[-1]
                    assert tail not in ('director', 'Controller', 'outer_u_v3')
                    if tail.startswith('director_'):
                        assert source.name == 'help_bridge.py' and tail == 'director_help'
    code = '''
import sys
from pathlib import Path
from integrations.gen2_ops.help_bridge import HelpBridge
from integrations.gen2_ops.kaggle_bridge import KaggleBridge
HelpBridge(Path(sys.argv[1])).request_help(task_id='fixture', invocation=1, reason='missing input')
assert KaggleBridge is not None
assert 'rsi_agent.director' not in sys.modules
assert not any(name.rsplit('.', 1)[-1] == 'outer_u_v3' for name in sys.modules)
'''
    subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)], cwd=REPO, check=True,
                   env={**os.environ, 'PYTHONPATH': str(REPO / 'integrations') + os.pathsep + os.getenv('PYTHONPATH', '')})
