import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from integrations.gen2_ops.asset_catalog import AssetCatalog, render_json, render_markdown


class AssetCatalogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "ASSET_CATALOG.json"
        self.path.write_text(json.dumps({
            "models": [
                {"name": "Whisper large", "architecture": "WhisperForConditionalGeneration",
                 "asset_path": "/mnt/ai/audio/whisper", "host": "gpu16",
                 "host_paths": {"gpu16": "/mnt/ai/audio/whisper", "gpu52": "/mnt/shared/asr/whisper"},
                 "size_bytes": 2147483648, "complete": True, "format": ["safetensors"], "directory_inode": 99},
                {"name": "Whisper base <old>|", "host": "gpu16", "asset_path": "/scratch/model",
                 "size_bytes": 500000, "complete": False},
            ],
            "datasets": [
                {"name": "CASMI training", "host": "gpu03", "asset_path": "/data/spectra",
                 "size_bytes": None, "complete": True, "topics": ["spectra"], "format": ["parquet"],
                 "safety_note": "needs_license_and_leak_check"},
            ],
        }))
        self.catalog = AssetCatalog(self.path, blind_mode=False)

    def test_combined_filters_use_matching_host_path(self):
        result = self.catalog.search(query="WHISPER large", modality="audio", kind="model", host="GPU52",
                                     path_contains="/shared/asr", min_bytes=1_000_000, max_bytes=3_000_000_000)
        self.assertEqual(result["matches"], 1)
        row = result["results"][0]
        self.assertEqual(row["host_paths"], {"gpu52": "/mnt/shared/asr/whisper"})
        self.assertNotIn("directory_inode", row)
        self.assertEqual(self.catalog.search(host="gpu52", path_contains="/ai/audio")["results"], [])

    def test_dataset_topic_and_unknown_size(self):
        result = self.catalog.search(kind="dataset", modality="spectra")
        self.assertEqual(result["results"][0]["safety_note"], "needs_license_and_leak_check")
        self.assertEqual(self.catalog.search(kind="dataset", max_bytes=4)["matches"], 0)

    def test_json_projection_and_markdown_escape(self):
        result = self.catalog.search(query="whisper")
        self.assertEqual(json.loads(render_json(result)), result)
        markdown = render_markdown(result)
        self.assertIn("2 of 2 matches", markdown)
        self.assertIn("&lt;old&gt;&#124;", markdown)
        self.assertEqual(self.catalog.search(query="whisper", limit=1)["results"][0]["name"], "Whisper large")

    def test_blind_search_does_not_read_catalog(self):
        with patch("integrations.gen2_ops.asset_catalog.read_object") as read:
            with self.assertRaises(PermissionError):
                AssetCatalog(self.path, blind_mode=True).search()
            read.assert_not_called()

    def test_invalid_size_and_limit_fail(self):
        for kwargs in ({"max_bytes": -1}, {"min_bytes": 2, "max_bytes": 1}, {"limit": 101}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.catalog.search(**kwargs)

    def test_filter_type_errors_are_clear_and_blind_permission_has_priority(self):
        for field, value in (("query", None), ("modality", []), ("host", 0), ("path_contains", {})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "must be strings"):
                self.catalog.search(**{field: value})
        with self.assertRaises(PermissionError):
            AssetCatalog(self.path, blind_mode=True).search(query=[])
