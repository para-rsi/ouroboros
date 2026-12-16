"""Artifact helpers and evaluator evidence contracts."""
from pathlib import Path
from integrations.ouroboros_core._contracts import (MAX_ARTIFACT_BYTES, MAX_ARTIFACT_FILES, artifact_hash, artifact_items, artifact_kind, capture_checkpoint, copy_artifact, digest, local_path, stored_path, verify_delivery)
class Evidence:
    def __init__(self, target=None, proxy=None, interval=None, exact=False, ruler=None,
                 parent_sha256=None, diagnostic='', invalid=None):
        self.target, self.proxy, self.interval, self.exact = target, proxy, interval, exact
        self.ruler, self.parent_sha256, self.diagnostic, self.invalid = ruler, parent_sha256, diagnostic, invalid
class Evaluator:
    def __init__(self, entry, measure, classify, fingerprint=artifact_hash,
                 target_ruler='independent_holdout', proxy_ruler='local_proxy', source='development'):
        self.entry, self.measure, self.classify, self.fingerprint = entry, measure, classify, fingerprint
        self.target_ruler, self.proxy_ruler, self.source = target_ruler, proxy_ruler, source
