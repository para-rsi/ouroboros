import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from rsi_agent.host_tools import assets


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
            with patch.object(assets,'CACHE_INDEX',index,create=True),patch('rsi_agent.host_tools.sources.host_kaggle_api',side_effect=AssertionError('do not download prepared public assets again')):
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


if __name__=='__main__':unittest.main()
