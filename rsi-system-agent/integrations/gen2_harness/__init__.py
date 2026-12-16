from importlib import import_module
_prefix = __name__.rpartition(".")[0]
import_module((_prefix + "." if _prefix else "") + "ouroboros_core._alias").forward(globals(), "ouroboros_harness")
