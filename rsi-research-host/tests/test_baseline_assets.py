import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from rsi_ml import baseline_assets as assets


class PublicAssetTests(unittest.TestCase):
    def test_prepared_imagenet_is_offline_and_private_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);original=root/'cache/hub/checkpoints/resnet34.pth'
            original.parent.mkdir(parents=True);original.write_bytes(b'original public weights')
            index=root/'index.json';index.write_text(json.dumps({'imagenet:resnet34':{'files_directory':str(root/'cache'),'source_url':'https://download.pytorch.org/models/resnet34-333f7ec4.pth'}}))
            out=root/'out';result=root/'result.json'
            with patch.object(assets,'CACHE_INDEX',index,create=True),patch('rsi_ml.baseline_sources.host_kaggle_api',side_effect=AssertionError('prepared assets need no network/account')):
                assets.download('imagenet','resnet34',out,result)
            value=json.loads(result.read_text());self.assertEqual(value['status'],'ready')
            copied=Path(value['files_directory'])/'hub/checkpoints/resnet34.pth'
            self.assertEqual(copied.read_bytes(),original.read_bytes())
            copied.write_bytes(b'own task changes')
            self.assertEqual(original.read_bytes(),b'original public weights')

    def test_prepared_model_avoids_duplicate_archive_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';cache.mkdir();(cache/'weights.pt').write_bytes(b'public')
            index=root/'index.json';index.write_text(json.dumps({'model:owner/model/PyTorch/variant/1':{'files_directory':str(cache),'source_url':'https://www.kaggle.com/models/owner/model'}}))
            result=root/'result.json'
            with patch.object(assets,'CACHE_INDEX',index,create=True),patch('rsi_ml.baseline_sources.host_kaggle_api',side_effect=AssertionError('do not download prepared public assets again')):
                assets.download('model','owner/model/PyTorch/variant/1',root/'out',result)
            self.assertEqual(json.loads(result.read_text())['status'],'ready')

    def test_http429_preserves_actual_status_and_server_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=root/'result.json'
            class API:
                def dataset_download_files(self,*args,**kwargs):
                    raise HTTPError('https://www.kaggle.com/public',429,'rate limited',{'Retry-After':'120'},None)
            with patch('rsi_ml.baseline_sources.host_kaggle_api',return_value=API()):
                assets.download('dataset','owner/data',root/'out',result)
            value=json.loads(result.read_text());self.assertEqual(value['http_status'],429);self.assertEqual(value['retry_after'],'120')


if __name__=='__main__':unittest.main()
