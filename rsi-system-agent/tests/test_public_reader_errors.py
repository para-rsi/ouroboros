"""A host reader failure must reach the requesting Agent without secret exception text."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from rsi_agent.host_tools import service


class PublicReaderErrorTests(unittest.TestCase):
    def test_http_failure_returns_status_without_private_error_details(self):
        with tempfile.TemporaryDirectory() as d:
            w=Path(d);(w/'control').mkdir()
            end=time.time()+20
            (w/'control/BASELINE_SUPPORT.json').write_text(json.dumps({'deadline_epoch':end}))
            request=w/'req-test.json';request.write_text(json.dumps({'deadline_epoch':end,'tool':'web_search','arguments':{'query':'fixture'}}))
            error=HTTPError('https://provider.example/private',503,'synthetic-secret-in-exception',None,None)
            with patch.object(service,'execute',side_effect=error):service.read_once(w,request)
            value=json.loads((w/'resp-test.json').read_text())
            self.assertEqual(value['status'],'error')
            self.assertEqual(value['error_type'],'HTTPError')
            self.assertEqual(value['http_status'],503)
            self.assertNotIn('synthetic-secret',json.dumps(value))
            self.assertNotIn('provider.example',json.dumps(value))
