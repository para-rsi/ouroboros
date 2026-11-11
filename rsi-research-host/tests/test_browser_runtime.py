import importlib.util,os,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parents[1]
class BrowserRuntimeTests(unittest.TestCase):
 def test_reuses_installed_full_chromium_and_the_public_network_route(self):
  spec=importlib.util.spec_from_file_location('browser_under_test',ROOT/'control/kaggle19-baseline-20261024/kaggle_read.py')
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  with tempfile.TemporaryDirectory() as d:
   exe=Path(d)/'chrome';exe.touch();pw=Mock();pw.chromium.executable_path=str(exe)
   page=pw.chromium.launch.return_value.new_context.return_value.new_page.return_value
   page.inner_text.return_value='nonempty body';page.locator.return_value.count.return_value=0
   with patch.object(module,'CHROME',None),patch.object(module,'cookies_for_playwright',return_value=[]),patch('playwright.sync_api.sync_playwright') as create,patch.dict(os.environ,{'https_proxy':'http://127.0.0.1:17891'}):
    create.return_value.start.return_value=pw;module.open_page('https://www.kaggle.com',scroll=False)
   launch=pw.chromium.launch.call_args.kwargs
   self.assertEqual(launch['executable_path'],str(exe));self.assertEqual(launch['proxy'],{'server':'http://127.0.0.1:17891'})

 def test_public_leaderboard_excludes_the_personalized_account_panel(self):
  spec=importlib.util.spec_from_file_location('public_lb_under_test',ROOT/'control/kaggle19-baseline-20261024/kaggle_read.py')
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  pw,browser,page=Mock(),Mock(),Mock()
  page.inner_text.return_value='Your Recent Submission Score: 9.5\nYour Work private history'
  page.eval_on_selector_all.return_value=[['1','Public team','1','2.5','x','y']]
  with patch.object(module,'open_page',return_value=(pw,browser,page)):
   result=module.leaderboard('competition',limit=1)
  self.assertEqual(result['rows'],[{'rank':1,'team':'Public team','score':2.5}])
  self.assertNotIn('text',result);self.assertNotIn('our_recent_score',result)
