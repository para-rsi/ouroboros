"""Exported source never inherits an unrelated workspace revision."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from rsi_agent.director import git_version


class SourceRevisionTests(unittest.TestCase):
    def test_parent_commits_do_not_change_an_untracked_source_export_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)
            def git(*args):
                return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.DEVNULL,text=True).strip()
            git('init')
            (repo/'pyproject.toml').write_text('[project]\nname="owner"\n')
            git('add','pyproject.toml')
            git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-m','one')
            first=git('rev-parse','HEAD')
            export=repo/'ignored-deployment/main';export.mkdir(parents=True)
            (export/'pyproject.toml').write_text('[project]\nname="export"\n')
            self.assertEqual(git_version(repo),first)
            self.assertIsNone(git_version(export))
            (repo/'pyproject.toml').write_text('[project]\nname="owner2"\n')
            git('add','pyproject.toml')
            git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-m','two')
            self.assertNotEqual(git('rev-parse','HEAD'),first)
            self.assertIsNone(git_version(export))
