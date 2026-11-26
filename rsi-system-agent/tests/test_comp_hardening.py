import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from rsi_agent.host_tools import assets


class FakeKaggleSingleFileAPI:
    def __init__(self, fail_once=True):
        self.fail_once = fail_once
        self.file_calls = []
        self.whole_calls = []

    def dataset_download_file(self, dataset, file_name, path=None, force=True, quiet=True):
        self.file_calls.append((dataset, file_name))
        if self.fail_once:
            self.fail_once = False
            raise ConnectionResetError(104, 'Connection reset by peer')
        dest = Path(path)
        if file_name.endswith('.pt'):
            # Simulate Kaggle wrapping a single file in a .zip archive
            zpath = dest / (Path(file_name).name + '.zip')
            with zipfile.ZipFile(zpath, 'w') as zf:
                zf.writestr(Path(file_name).name, b'PT_WEIGHTS_BYTES')
        else:
            (dest / Path(file_name).name).write_text('# aligned helper\n', encoding='utf-8')
        # Also leave a partial file that must be ignored
        (dest / (Path(file_name).name + '.kaggle-partial')).write_text('partial')

    def dataset_download_files(self, *args, **kwargs):
        self.whole_calls.append(args)
        raise AssertionError('Whole-dataset download must not be called when files are specified')


class CompetitionHardeningTests(unittest.TestCase):
    def test_single_file_kaggle_dataset_download_retries_unpacks_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_idx = tmp_path / 'public-assets-cache.json'
            out1 = tmp_path / 'run1'
            res1 = tmp_path / 'res1.json'
            fake_api = FakeKaggleSingleFileAPI(fail_once=True)

            env_patch = {'RSI_KAGGLE_FILES': json.dumps(['fpnet_fold0.pt', 'sub/aligned_public_priors.py'])}
            with patch.object(assets, 'CACHE_INDEX', cache_idx), \
                 patch.dict(os.environ, env_patch, clear=False), \
                 patch('rsi_agent.host_tools.sources.host_kaggle_api', return_value=fake_api), \
                 patch('rsi_agent.host_tools.assets.time.sleep', return_value=None):
                assets.download('dataset', 'dmitriigluzdov/casmi26-fold-safe-fpnet/5', out1, res1)

            r1 = json.loads(res1.read_text(encoding='utf-8'))
            self.assertEqual(r1['status'], 'ready', r1)
            self.assertEqual(r1['file_count'], 2)
            self.assertEqual(r1['selected_files'], ['fpnet_fold0.pt', 'sub/aligned_public_priors.py'])
            self.assertEqual((out1 / 'files/fpnet_fold0.pt').read_bytes(), b'PT_WEIGHTS_BYTES')
            self.assertIn('aligned helper', (out1 / 'files/sub/aligned_public_priors.py').read_text())
            # First file failed once (Errno 104) then succeeded, second succeeded -> 3 calls total
            self.assertEqual(len(fake_api.file_calls), 3)
            self.assertEqual(fake_api.whole_calls, [])
            self.assertTrue(cache_idx.is_file())

            # Second download to a different workspace must hit CACHE_INDEX with zero API calls
            out2 = tmp_path / 'run2'
            res2 = tmp_path / 'res2.json'
            with patch.object(assets, 'CACHE_INDEX', cache_idx), \
                 patch.dict(os.environ, env_patch, clear=False), \
                 patch('rsi_agent.host_tools.sources.host_kaggle_api', side_effect=AssertionError('Must reuse cache')):
                assets.download('dataset', 'dmitriigluzdov/casmi26-fold-safe-fpnet/5', out2, res2)

            r2 = json.loads(res2.read_text(encoding='utf-8'))
            self.assertEqual(r2['status'], 'ready', r2)
            self.assertTrue(r2['prepared_cache_used'])
            self.assertEqual((out2 / 'files/fpnet_fold0.pt').read_bytes(), b'PT_WEIGHTS_BYTES')

    def test_normalize_kaggle_files_rejects_traversal(self):
        self.assertEqual(assets._normalize_kaggle_files(['./a.pt', 'dir/b.npy', 'a.pt']), ['a.pt', 'dir/b.npy'])
        with self.assertRaises(ValueError):
            assets._normalize_kaggle_files(['../secret.txt'])
        with self.assertRaises(ValueError):
            assets._normalize_kaggle_files(['/etc/passwd'])

    def test_slim_competition_roles_and_skill_stay_under_budget_with_hardening_rules(self):
        repo = Path(__file__).resolve().parents[1]
        d_role = repo / 'integrations/kaggle-auto/competition_director_role.md'
        e_role = repo / 'integrations/kaggle-auto/competition_executor_role.md'
        skill = repo / 'skills/rsi-agent-competition/SKILL.md'
        self.assertLess(d_role.stat().st_size, 2048, f'director role too big: {d_role.stat().st_size}B')
        self.assertLess(e_role.stat().st_size, 2048, f'executor role too big: {e_role.stat().st_size}B')
        self.assertLess(skill.stat().st_size, 3072, f'skill too big: {skill.stat().st_size}B')
        self.assertIn('inputs/startpoint', d_role.read_text(encoding='utf-8'))
        self.assertIn('checkpoint', e_role.read_text(encoding='utf-8'))
        self.assertIn('600–1200s', skill.read_text(encoding='utf-8'))
        self.assertIn('files', skill.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
