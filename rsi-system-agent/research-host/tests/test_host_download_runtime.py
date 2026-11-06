import importlib.util,os,sys,unittest
from pathlib import Path
from unittest.mock import patch

class DownloadRuntimeTests(unittest.TestCase):
 def test_hf_uses_the_same_python_environments_executable(self):
  import rsi_ml.baseline_assets as original
  spec=importlib.util.spec_from_file_location('isolated_assets_runtime',original.__file__)
  module=importlib.util.module_from_spec(spec)
  env=dict(os.environ);env.pop('HF_CLI',None)
  with patch.dict(os.environ,env,clear=True),patch.object(sys,'executable','/owned/project/.venv/bin/python'):
   spec.loader.exec_module(module)
  self.assertEqual(module.HF_CLI,'/owned/project/.venv/bin/hf')
 def test_explicit_download_executable_is_preserved(self):
  import rsi_ml.baseline_assets as original
  spec=importlib.util.spec_from_file_location('explicit_assets_runtime',original.__file__)
  module=importlib.util.module_from_spec(spec)
  with patch.dict(os.environ,{'HF_CLI':'/approved/hf'}):spec.loader.exec_module(module)
  self.assertEqual(module.HF_CLI,'/approved/hf')
