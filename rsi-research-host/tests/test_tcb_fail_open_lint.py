"""TCB-only AST CI lint forbidding fail-open boolean defaults in irreversible Host TCB files."""
import ast
from pathlib import Path
import unittest

HOST_ROOT = Path(__file__).resolve().parents[1]
TCB_FILES = (
    'src/rsi_ml/mid_publisher.py',
    'src/rsi_ml/mid_delivery.py',
    'src/rsi_ml/mid_quota.py',
    'src/rsi_ml/kaggle_pool.py',
    'src/rsi_ml/type_c_validator.py',
    'src/rsi_ml/candidate_evaluation.py',
)
FAIL_OPEN_KEYS = frozenset({'ok', 'valid', 'passed', 'is_private', 'isPrivate', 'verified', 'verified_private'})


def find_tcb_fail_open_defaults(source: str, filename: str = '<string>') -> list[str]:
    tree, hits = ast.parse(source, filename=filename), []

    def _key(node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get' and node.args:
            if isinstance(node.args[0], ast.Constant) and node.args[0].value in FAIL_OPEN_KEYS:
                return node.args[0].value
        return None

    for node in ast.walk(tree):
        key = _key(node)
        if key is not None:
            dflt = node.args[1] if len(node.args) >= 2 else next((kw.value for kw in node.keywords if kw.arg == 'default'), None)
            if isinstance(dflt, ast.Constant) and dflt.value is True:
                hits.append(f'{filename}:{node.lineno}: fail-open .get({key!r}, True)')
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.IsNot, ast.NotEq)):
            sides = (node.left, node.comparators[0])
            keys = [_key(s) for s in sides]
            if any(keys) and any(isinstance(s, ast.Constant) and s.value is False for s in sides):
                hits.append(f'{filename}:{node.lineno}: fail-open .get({next(k for k in keys if k)!r}) is not False')
    return hits


class TcbFailOpenAstLintTests(unittest.TestCase):
    def test_explicit_tcb_files_have_zero_fail_open_boolean_defaults(self):
        violations = []
        for rel in TCB_FILES:
            path = HOST_ROOT / rel
            self.assertTrue(path.is_file(), f'Listed TCB file missing: {rel}')
            violations.extend(find_tcb_fail_open_defaults(path.read_text(encoding='utf-8'), rel))
        self.assertEqual(violations, [], '\n'.join(violations))

    def test_ast_lint_catches_fail_open_patterns_and_allows_fail_closed(self):
        bad_cases = [
            'x = dv.get("valid", True)',
            'x = res.get("ok", True)',
            'x = res.get("passed", True)',
            'x = meta.get("is_private", True)',
            'x = meta.get("isPrivate", default=True)',
            'if dv.get("valid") is not False: pass',
            'if False != dv.get("valid"): pass',
        ]
        for snippet in bad_cases:
            with self.subTest(snippet=snippet):
                self.assertTrue(find_tcb_fail_open_defaults(snippet), f'Expected violation for: {snippet}')

        good_cases = [
            'if dv.get("valid") is True: pass',
            'if dv.get("valid", False): pass',
            'if cfg.get("enabled", True): pass',
            'if meta.get("is_private") is not True: raise RuntimeError("blocked")',
        ]
        for snippet in good_cases:
            with self.subTest(snippet=snippet):
                self.assertEqual(find_tcb_fail_open_defaults(snippet), [])


if __name__ == '__main__':
    unittest.main()
