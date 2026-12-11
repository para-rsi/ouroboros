import importlib.util
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
import unittest
import os
import tempfile
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('scientific_probe',
    Path(__file__).resolve().parents[1]/'remote-runtime/probe_python.py')
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


class PythonProfileTests(unittest.TestCase):
    def test_installed_library_does_not_imply_its_build_tool_is_on_path(self):
        with patch.object(profile.shutil, 'which', return_value=None):
            result=profile.probe([], ['ninja'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['missing_executables'], ['ninja'])

    def test_task_mounted_build_tool_is_executable_through_the_default_path(self):
        with tempfile.TemporaryDirectory() as d:
            tool=Path(d)/'ninja';tool.write_text('#!/bin/sh\nexit 0\n');tool.chmod(0o755)
            with patch.dict(os.environ, {'PATH':d}):
                result=profile.probe([], ['ninja'])
            self.assertTrue(result['passed'])
            self.assertEqual(result['executables']['ninja'],str(tool))

    def test_existing_vllm_rejects_a_different_torch_abi(self):
        installed = SimpleNamespace(version='0.19.1', requires=['torch==2.10.0'])
        with patch.object(profile.metadata, 'distribution', return_value=installed), \
             patch.object(profile.metadata, 'version', return_value='2.11.0'), \
             patch.object(profile.importlib, 'import_module', return_value=SimpleNamespace(LLM=object())):
            result = profile.probe(['vllm'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['dependency_errors'][0]['requires'], 'torch==2.10.0')

    def test_lazy_native_failure_is_not_a_successful_top_level_import(self):
        class LazyVLLM:
            @property
            def LLM(self):
                raise ImportError('undefined symbol: c10::MessageLogger')
        installed = SimpleNamespace(version='0.20.0', requires=['torch==2.11.0'])
        with patch.object(profile.metadata, 'distribution', return_value=installed), \
             patch.object(profile.metadata, 'version', return_value='2.11.0'), \
             patch.object(profile.importlib, 'import_module', return_value=LazyVLLM()):
            result = profile.probe(['vllm'])
        self.assertEqual(result['dependency_errors'], [])
        self.assertFalse(result['passed'])
        self.assertEqual(result['import_errors'][0]['error_type'], 'ImportError')

    def test_matching_cuda_build_and_lazy_native_import_pass(self):
        installed = SimpleNamespace(version='0.20.0', requires=[
            'torch==2.11.0', 'missing-on-windows; sys_platform == "win32"'])
        with patch.object(profile.metadata, 'distribution', return_value=installed), \
             patch.object(profile.metadata, 'version', return_value='2.11.0+cu130'), \
             patch.object(profile.importlib, 'import_module', return_value=SimpleNamespace(LLM=object())):
            self.assertTrue(profile.probe(['vllm'])['passed'])

    def test_missing_dependency_is_explicit(self):
        installed = SimpleNamespace(version='0.20.0', requires=['torch==2.11.0'])
        with patch.object(profile.metadata, 'distribution', return_value=installed), \
             patch.object(profile.metadata, 'version', side_effect=metadata.PackageNotFoundError), \
             patch.object(profile.importlib, 'import_module', return_value=SimpleNamespace(LLM=object())):
            result = profile.probe(['vllm'])
        self.assertFalse(result['passed'])
        self.assertIsNone(result['dependency_errors'][0]['installed'])
