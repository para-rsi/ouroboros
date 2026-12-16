"""Resolve legacy module paths to the same objects as their canonical imports."""
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys

def forward(namespace, package):
    old = namespace["__name__"]
    new = old.removesuffix(old.split(".")[-1]) + package
    class Alias(MetaPathFinder, Loader):
        _alias_old = old
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith(old + ".") and (spec := find_spec(new + fullname[len(old):])):
                return spec_from_loader(fullname, self, is_package=spec.submodule_search_locations is not None)
        def create_module(self, spec):
            module = import_module(new + spec.name[len(old):])
            spec.loader_state = module.__spec__
            return module
        def exec_module(self, module):
            module.__spec__ = module.__spec__.loader_state
        def get_code(self, fullname):
            name = new + fullname[len(old):]
            return find_spec(name).loader.get_code(name)
    if not any(getattr(f, "_alias_old", None) == old for f in sys.meta_path):
        sys.meta_path.insert(0, Alias())
    target = import_module(new)
    namespace.update(__path__=target.__path__, __all__=getattr(target, "__all__", []), __getattr__=lambda name: getattr(target, name))
