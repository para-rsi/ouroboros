import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from rsi_ml import baseline_m0

from rsi_ml.baseline_m0 import install, validate


class M0Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ws = Path(self.temp.name) / 'run'

    def test_empty_view_preserves_p_and_has_no_updater(self):
        info = install(self.ws)
        self.assertEqual(info['P'], 'p002')
        self.assertEqual(info['active_memory_entries'], 0)
        self.assertEqual(info['U'], 'disabled')
        self.assertEqual((self.ws / '.agents/skills/rsi-loop/references/research.md').read_bytes(),
                         (baseline_m0.PACKAGE / 'references/research.md').read_bytes())
        self.assertEqual(validate(self.ws, session_id=info['native_session_id']), info)

    def test_previous_p3_binding_is_not_accepted_as_p002(self):
        import json
        install(self.ws)
        path = self.ws / 'control/SKILL_BINDING.json'
        binding = json.loads(path.read_text());binding['P'] = 'p-e2-r3';path.write_text(json.dumps(binding))
        with self.assertRaisesRegex(ValueError, 'binding differs'):
            validate(self.ws)

    def test_copying_a_memory_entry_is_rejected_even_if_binding_says_empty(self):
        install(self.ws)
        p = self.ws / '.agents/skills/rsi-loop/references/entries/G1.md'
        p.parent.mkdir(); p.write_text('old cross-task experience')
        with self.assertRaisesRegex(ValueError, 'additional'):
            validate(self.ws)

    def test_moving_memory_into_the_p_file_is_rejected(self):
        install(self.ws)
        p = self.ws / '.agents/skills/rsi-loop/references/research.md'
        p.write_text(p.read_text() + '\nold memory copied into P\n')
        with self.assertRaisesRegex(ValueError, 'changed'):
            validate(self.ws)

    def test_prior_history_mount_and_context_are_rejected(self):
        install(self.ws)
        old = Path(self.temp.name) / 'old-history';old.mkdir()
        (self.ws / 'history').symlink_to(old, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'prior history'):
            validate(self.ws)
        (self.ws / 'history').unlink()
        with self.assertRaisesRegex(ValueError, 'external mount'):
            validate(self.ws, readonly_extra=[old])
        with self.assertRaisesRegex(ValueError, 'native session'):
            validate(self.ws, session_id='old-native-id')

    def test_old_package_is_preserved_instead_of_relabelled(self):
        p = self.ws / '.agents/memory/INDEX.md';p.parent.mkdir(parents=True);p.write_text('m-e2-r2')
        with self.assertRaisesRegex(ValueError, 'Preserve'):
            install(self.ws)
        self.assertEqual(p.read_text(), 'm-e2-r2')

    def test_new_workspace_cannot_inherit_a_native_conversation(self):
        p = self.ws / '.agent-home/project/old-session.jsonl';p.parent.mkdir(parents=True);p.write_text('{}\n')
        with self.assertRaisesRegex(ValueError, 'fresh native'):
            install(self.ws)

    def test_registered_task_cannot_opt_out_by_replacing_binding(self):
        import json
        install(self.ws)
        registry = Path(self.temp.name) / 'registry.json'
        registry.write_text(json.dumps({'workspaces': [{'workspace': str(self.ws)}]}))
        (self.ws / 'control/SKILL_BINDING.json').write_text(json.dumps({'P': 'p-e2-r3', 'M': 'm-shared-engineering-r1'}))
        with patch.object(baseline_m0, 'REGISTRY', registry):
            self.assertTrue(baseline_m0.required_for(self.ws))
            with self.assertRaisesRegex(ValueError, 'binding differs'):
                validate(self.ws)

    def test_registered_research_does_not_bypass_launch_hold(self):
        import json
        install(self.ws)
        registry = Path(self.temp.name) / 'registry.json'
        hold = Path(self.temp.name) / 'hold.json'
        registry.write_text(json.dumps({'workspaces': [{'workspace': str(self.ws)}]}))
        hold.write_text(json.dumps({'new_launches_allowed': False, 'reason': 'condition review'}))
        with patch.object(baseline_m0, 'REGISTRY', registry), patch.object(baseline_m0, 'LAUNCH_HOLD', hold):
            with self.assertRaisesRegex(ValueError, 'launch is held'):
                baseline_m0.check_launch(self.ws)
            hold.write_text(json.dumps({'new_launches_allowed': False, 'reason': 'other tasks pending', 'admitted_workspaces':['another-task']}))
            with self.assertRaisesRegex(ValueError, 'launch is held'):
                baseline_m0.check_launch(self.ws)
            hold.write_text(json.dumps({'new_launches_allowed': False, 'reason': 'other tasks pending', 'admitted_workspaces':[self.ws.name]}))
            baseline_m0.check_launch(self.ws)


if __name__ == '__main__':
    unittest.main()
