#!/usr/bin/env python3
"""Compatibility shim forwarding build_gen2_thin_wheel.py to build_ouroboros_core_wheel.py."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ouroboros_core_wheel as _impl
if __name__ == "__main__":
    raise SystemExit(_impl.main())
sys.modules[__name__] = _impl
