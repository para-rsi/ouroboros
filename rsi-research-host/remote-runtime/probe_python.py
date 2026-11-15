"""Probe installed requirements and lazy native imports in a Host GPU job.

Model loading and inference remain separate acceptance steps; imports alone do
not establish model compatibility or a research result.
"""
import argparse
import importlib
from importlib import metadata
import json
import shutil
import sys

from packaging.requirements import Requirement


def probe(packages, executables=()):
    result = {'python': sys.executable, 'versions': {}, 'dependency_errors': [],
              'import_errors': [], 'executables': {}, 'missing_executables': []}
    for name in executables:
        path = shutil.which(name)
        if path:
            result['executables'][name] = path
        else:
            result['missing_executables'].append(name)
    for name in packages:
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            result['dependency_errors'].append({'package': name, 'error': 'not installed'})
            continue
        result['versions'][name] = distribution.version
        for text in distribution.requires or []:
            requirement = Requirement(text)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                installed = metadata.version(requirement.name)
            except metadata.PackageNotFoundError:
                installed = None
            if installed is None or not requirement.specifier.contains(installed):
                result['dependency_errors'].append({'package': name, 'requires': text,
                                                    'installed': installed})
        try:
            module = importlib.import_module(name.replace('-', '_'))
            # vllm's top-level import alone misses the real 27B ABI failure.
            if name == 'vllm':
                getattr(module, 'LLM')
        except Exception as error:
            result['import_errors'].append({'package': name, 'error_type': type(error).__name__,
                                            'reason': str(error)})
    result['passed'] = not (result['dependency_errors'] or result['import_errors'] or result['missing_executables'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packages', nargs='+')
    parser.add_argument('--executable', action='append', default=[])
    args = parser.parse_args()
    result = probe(args.packages, args.executable)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result['passed'] else 1)
