import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from rsi_agent.host_tools import assets
from rsi_agent.host_tools import assets_cache, assets_github, assets_huggingface


class PublicAssetTests(unittest.TestCase):
    def test_python_asset_uses_a_task_overlay_without_downloading_transitive_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'asset';result=root/'result.json';calls=[]
            def prepare(command,**kwargs):
                calls.append(command);target=Path(command[command.index('--target')+1])
                (target/'example_dep').mkdir(parents=True);(target/'example_dep/__init__.py').write_text('')
                metadata=target/'example_dep-1.2.3.dist-info';metadata.mkdir()
                (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: example-dep\nVersion: 1.2.3\nRequires-Dist: torch>=2\n')
                return SimpleNamespace(returncode=0)
            with patch.object(assets.shutil,'which',return_value='/fixture/uv'),patch.object(assets.subprocess,'run',side_effect=prepare):
                value=assets._prepare_python('example-dep>=1.0',output,result,time.time()+30)
            self.assertEqual(value['status'],'ready');self.assertEqual(value['resolved_version'],'1.2.3')
            self.assertFalse(value['dependencies_installed']);self.assertEqual(value['target_runtime_validation'],'not_run')
            self.assertIn('--no-deps',calls[0]);self.assertIn('--no-build',calls[0])
            self.assertEqual(Path(value['files_directory']),output/'files')
            with patch.object(assets.subprocess,'run',side_effect=AssertionError('Reuse existing prepared files')):
                self.assertEqual(assets._prepare_python('example-dep>=1.0',output,result,time.time()+30),value)

    def test_failed_python_preparation_keeps_logs_and_does_not_claim_usable_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'asset';result=root/'result.json'
            with patch.object(assets.shutil,'which',return_value='/fixture/uv'),patch.object(assets.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
                value=assets._prepare_python('example-dep==1.0',output,result,time.time()+30)
            self.assertEqual(value['status'],'failed')
            self.assertFalse((output/'SOURCE.json').exists());self.assertTrue((output/'prepare.log').exists())

    def test_prepared_model_avoids_duplicate_archive_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';cache.mkdir();(cache/'weights.pt').write_bytes(b'public')
            index=root/'index.json';index.write_text(json.dumps({'model:owner/model/PyTorch/variant/1':{'files_directory':str(cache),'source_url':'https://www.kaggle.com/models/owner/model'}}))
            result=root/'result.json'
            with patch.object(assets_cache,'CACHE_INDEX',index,create=True),patch('rsi_agent.host_tools.sources.host_kaggle_api',side_effect=AssertionError('do not download prepared public assets again')):
                assets.download('model','owner/model/PyTorch/variant/1',root/'out',result)
            self.assertEqual(json.loads(result.read_text())['status'],'ready')

    def test_http429_preserves_actual_status_and_server_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=root/'result.json'
            class API:
                def dataset_download_files(self,*args,**kwargs):
                    raise HTTPError('https://www.kaggle.com/public',429,'rate limited',{'Retry-After':'120'},None)
            with patch('rsi_agent.host_tools.sources.host_kaggle_api',return_value=API()):
                assets.download('dataset','owner/data',root/'out',result)
            value=json.loads(result.read_text());self.assertEqual(value['http_status'],429);self.assertEqual(value['retry_after'],'120')

    def test_python_asset_honors_target_python_version_and_emits_workspace_relative_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);ws=root/'workspace';output=ws/'artifacts/public-assets/python/dep1';result=ws/'result.json';calls=[]
            def prepare(command,**kwargs):
                calls.append(command);target=Path(command[command.index('--target')+1])
                (target/'abi_dep').mkdir(parents=True);(target/'abi_dep/__init__.py').write_text('')
                metadata=target/'abi_dep-2.0.0.dist-info';metadata.mkdir()
                (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: abi-dep\nVersion: 2.0.0\n')
                return SimpleNamespace(returncode=0)
            with patch.object(assets.shutil,'which',return_value='/fixture/uv'),patch.object(assets.subprocess,'run',side_effect=prepare):
                value=assets._prepare_python('abi-dep==2.0.0',output,result,time.time()+30,workspace=ws,python_version='3.11')
            self.assertEqual(value['status'],'ready')
            self.assertEqual(value['target_python_version'],'3.11')
            self.assertEqual(value['workspace_relative_directory'],'artifacts/public-assets/python/dep1/files')
            self.assertIn('--python-version',calls[0])
            self.assertEqual(calls[0][calls[0].index('--python-version')+1],'3.11')

    def test_kernel_output_resolves_version_and_preserves_zip_outputs_as_files(self):
        import io, sys, types
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ws = root / 'ws'
            (ws / 'control').mkdir(parents=True)
            (ws / 'control/BASELINE_SUPPORT.json').write_text(json.dumps({'deadline_epoch': time.time() + 60, 'gpu_mib': 0}))
            (ws / 'PUBLIC_ASSET_REQUEST.json').write_text(json.dumps({'id': 'k1', 'kind': 'kernel', 'ref': 'owner/nb', 'mode': 'latest'}))
            seen_labels = []
            class FakeKernelsClient:
                def list_kernel_session_output(_, req):
                    seen_labels.append(getattr(req, 'version_label', None))
                    return SimpleNamespace(
                        files=[SimpleNamespace(file_name='submission.zip', url='https://example.test/sub.zip'),
                               SimpleNamespace(file_name='sub/metrics.json', url='https://example.test/m.json')],
                        log='ok\n', next_page_token=None,
                    )
            class FakeKaggleClient:
                def __enter__(self): return SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=FakeKernelsClient()))
                def __exit__(self, *a): return False
            class FakeAPI:
                def build_kaggle_client(self): return FakeKaggleClient()
            class FakeOpener:
                def open(self, req, timeout=300):
                    return io.BytesIO(b'PK-zip-bytes' if req.full_url.endswith('.zip') else b'{"score":1}')
            fake_kt = types.ModuleType('kagglesdk.kernels.types.kernels_api_service')
            fake_kt.ApiListKernelSessionOutputRequest = SimpleNamespace
            def child(command, *a, **kw):
                assets.download(*command[3:])
                return SimpleNamespace(returncode=0)
            with patch.dict(sys.modules, {'kagglesdk': types.ModuleType('kagglesdk'),
                                          'kagglesdk.kernels': types.ModuleType('kagglesdk.kernels'),
                                          'kagglesdk.kernels.types': types.ModuleType('kagglesdk.kernels.types'),
                                          'kagglesdk.kernels.types.kernels_api_service': fake_kt}), \
                 patch('rsi_agent.host_tools.sources.host_kaggle_api', return_value=FakeAPI()), \
                 patch('rsi_agent.host_tools.sources.current_kernel_version', return_value=14), \
                 patch('urllib.request.build_opener', return_value=FakeOpener()), \
                 patch.object(assets.subprocess, 'run', side_effect=child), \
                 patch.object(assets_cache, 'CACHE_INDEX', root / 'empty-index'):
                receipt = assets.process_assets(ws)
            self.assertEqual(receipt['status'], 'ready')
            res = receipt['result']
            self.assertEqual(res['kind'], 'kernel_output')
            self.assertEqual(res['resolved_version'], '14')
            self.assertEqual(res['score_version_binding'], 'not_verified')
            self.assertEqual(seen_labels, ['v14'])
            files_dir = Path(res['files_directory'])
            self.assertEqual((files_dir / 'submission.zip').read_bytes(), b'PK-zip-bytes')
            self.assertEqual((files_dir / 'sub/metrics.json').read_bytes(), b'{"score":1}')

    def test_github_asset_resolves_commit_sha_and_strips_archive_root(self):
        import io, tarfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); out = root / 'gh'; result = root / 'result.json'
            sha = 'd' * 40
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode='w:gz') as tf:
                payload = ('x' * 75000).encode()
                info = tarfile.TarInfo(name=f'squares-{sha}/packing/manifest.json')
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            archive_bytes = buf.getvalue()
            class FakeOpener:
                def open(self, req, timeout=300):
                    return io.BytesIO(archive_bytes)
            with patch.object(assets_github, '_github_sha', return_value=sha), \
                 patch('urllib.request.build_opener', return_value=FakeOpener()), \
                 patch.object(assets_cache, 'CACHE_INDEX', root / 'empty-index'):
                assets.download('github', 'jlevy/squares', out, result)
            res = json.loads(result.read_text())
            self.assertEqual(res['status'], 'ready')
            self.assertEqual(res['resolved_version'], sha)
            extracted = Path(res['files_directory']) / 'packing/manifest.json'
            self.assertEqual(extracted.stat().st_size, 75000)

    def test_policy_allowed_asset_kinds_and_blocked_substrings_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            ws = Path(directory) / 'ws'
            assets.save(ws / 'control/BASELINE_SUPPORT.json', {
                'deadline_epoch': 9999999999, 'gpu_mib': 0,
                'tool_capabilities': ['public_asset'],
                'allowed_asset_kinds': ['hf', 'python'],
                'blocked_asset_substrings': ['aerial-cactus'],
            })
            assets.save(ws / 'PUBLIC_ASSET_REQUEST.json', {'id': 'k1', 'kind': 'kernel', 'ref': 'a/b'})
            r1 = assets.process_assets(ws)
            self.assertEqual(r1['status'], 'failed')
            self.assertIn('disabled by policy', r1['detail'])
            assets.save(ws / 'PUBLIC_ASSET_REQUEST.json', {'id': 'h1', 'kind': 'hf', 'ref': 'user/aerial-cactus-ft'})
            r2 = assets.process_assets(ws)
            self.assertEqual(r2['status'], 'failed')
            self.assertIn('blocked by policy', r2['detail'])

    def test_python_asset_include_deps_writes_excludes_and_omits_no_deps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); output = root / 'asset'; result = root / 'result.json'; calls = []
            def prepare(command, **kwargs):
                calls.append(command); target = Path(command[command.index('--target') + 1])
                (target / 'pkg_a').mkdir(parents=True); (target / 'pkg_a/__init__.py').write_text('')
                m1 = target / 'pkg_a-1.0.0.dist-info'; m1.mkdir()
                (m1 / 'METADATA').write_text('Metadata-Version: 2.1\nName: pkg-a\nVersion: 1.0.0\nRequires-Dist: dep-b\n')
                m2 = target / 'dep_b-0.2.0.dist-info'; m2.mkdir()
                (m2 / 'METADATA').write_text('Metadata-Version: 2.1\nName: dep-b\nVersion: 0.2.0\n')
                return SimpleNamespace(returncode=0)
            with patch.object(assets.shutil, 'which', return_value='/fixture/uv'), \
                 patch.object(assets.subprocess, 'run', side_effect=prepare):
                val = assets._prepare_python('pkg-a==1.0.0', output, result, time.time() + 30,
                                             python_version='3.11', include_deps=True)
            self.assertEqual(val['status'], 'ready')
            self.assertTrue(val['dependencies_installed'])
            self.assertEqual(val['installed_distributions'], ['dep-b==0.2.0', 'pkg-a==1.0.0'])
            self.assertNotIn('--no-deps', calls[0])
            self.assertIn('--excludes', calls[0])
            ex_txt = Path(calls[0][calls[0].index('--excludes') + 1]).read_text()
            self.assertIn('torch', ex_txt)

    def test_hf_dataset_and_dual_route_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); out = root / 'ds'; result = root / 'result.json'
            sha = 'a' * 40
            seen = []
            def fake_run(cmd, env=None, **kwargs):
                seen.append((cmd, env.get('HF_ENDPOINT'), env.get('HTTPS_PROXY')))
                if len(seen) == 1:
                    return SimpleNamespace(returncode=1, stdout='', stderr='mirror 404')
                d = Path(cmd[cmd.index('--local-dir') + 1])
                d.mkdir(parents=True, exist_ok=True)
                (d / 'data.parquet').write_bytes(b'PAR1')
                return SimpleNamespace(returncode=0, stdout='ok', stderr='')
            with patch.object(assets_huggingface, '_hf_sha', return_value=sha), \
                 patch.object(assets_huggingface, '_hf_routes', return_value=[('https://hf-mirror.com', None), ('https://huggingface.co', 'http://127.0.0.1:17891')]), \
                 patch.object(assets.subprocess, 'run', side_effect=fake_run), \
                 patch.object(assets_cache, 'CACHE_INDEX', root / 'empty-index'):
                assets.download('hf_dataset', 'org/demo-ds', out, result)
            res = json.loads(result.read_text())
            self.assertEqual(res['status'], 'ready')
            self.assertEqual(res['kind'], 'hf_dataset')
            self.assertEqual(res['repo_type'], 'dataset')
            self.assertEqual(res['download_endpoint'], 'https://huggingface.co')
            self.assertIn('--repo-type', seen[0][0])
            self.assertEqual(seen[0][1], 'https://hf-mirror.com')
            self.assertIsNone(seen[0][2])
            self.assertEqual(seen[1][1], 'https://huggingface.co')
            self.assertEqual(seen[1][2], 'http://127.0.0.1:17891')


if __name__=='__main__':unittest.main()
