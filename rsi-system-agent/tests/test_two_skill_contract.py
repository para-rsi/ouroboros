"""The actual frozen research context is small and its instructions are usable."""
import re
from pathlib import Path
import tempfile
import unittest
from urllib.parse import unquote, urlsplit

from test_kaggle_auto_bridge import bridge


def assert_two_skill_context(test, frozen):
    skills = sorted(p.parent.name for p in frozen.rglob('SKILL.md'))
    test.assertEqual(skills, ['rsi-agent', 'rsi-kaggle-ops'])
    for document in frozen.rglob('*.md'):
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', document.read_text()):
            link = urlsplit(target)
            if link.scheme or not link.path:
                continue
            path = (document.parent / unquote(link.path)).resolve()
            test.assertTrue(path.is_relative_to(frozen.resolve()), (document, target))
            test.assertTrue(path.exists(), (document, target))
    test.assertTrue((frozen / 'integrations/kaggle-auto/task-guide.md').is_file())
    for script in ('discover.py', 'regression.py'):
        test.assertTrue((frozen / 'library/rsi-kaggle-ops/scripts' / script).is_file())


class TwoSkillContractTest(unittest.TestCase):
    def test_actual_freeze_has_two_skills_and_resolvable_instructions(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen = Path(directory) / 'frozen'
            bridge.freeze(frozen)
            assert_two_skill_context(self, frozen)

