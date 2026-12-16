#!/usr/bin/env python3
"""Compatibility shim forwarding gen2_telemetry_sync.py to ouroboros_telemetry_sync.py."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ouroboros_telemetry_sync as _impl
if __name__ == "__main__":
    raise SystemExit(_impl.main())
sys.modules[__name__] = _impl
