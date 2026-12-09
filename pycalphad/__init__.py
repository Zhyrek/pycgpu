import warnings
warnings.filterwarnings('ignore', message='divide by zero encountered in log')
warnings.filterwarnings('ignore', message='invalid value encountered in true_divide')

from pycalphad.core.errors import *
import pycalphad.variables as v
from pycalphad.io.database import Database

# Trigger format extension hooks
import pycalphad.io.tdb
import pycalphad.io.cs_dat

from pycalphad.model import Model, ReferenceState

from pycalphad.core.calculate import calculate
from pycalphad.core.equilibrium import equilibrium
from pycalphad.core.workspace import Workspace
from pycalphad.property_framework import as_property

# Plotting pulls in matplotlib, so it is imported on first use (PEP 562).
# name -> (module, attribute or None for the module itself)
_LAZY_IMPORTS = {
    'eqplot': ('pycalphad.plot.eqplot', 'eqplot'),
    'binplot': ('pycalphad.mapping.compat_api', 'binplot'),
    'ternplot': ('pycalphad.mapping.compat_api', 'ternplot'),
    'plot': ('pycalphad.plot', None),
    'mapping': ('pycalphad.mapping', None),
}


def __getattr__(name):
    if name in _LAZY_IMPORTS:
        from importlib import import_module
        module_name, attr_name = _LAZY_IMPORTS[name]
        val = import_module(module_name)
        if attr_name is not None:
            val = getattr(val, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals().keys()) | set(_LAZY_IMPORTS.keys()))

# Set the version of pycalphad
try:
    from ._dev import get_version
    # We have a local (editable) installation and can get the version based on the
    # source control management system at the project root.
    __version__ = get_version(root='..', relative_to=__file__)
    del get_version
except (ImportError, LookupError):
    # Fall back on the metadata of the installed package
    # ImportError occurs if there's no ._dev
    # LookupError occurs if get_version fails
    from importlib.metadata import version
    __version__ = version("pycalphad")
    del version


# Import any plugins (packages starting with "pycalphad_")
# Trigger code that registers extensions (e.g. Database formats)
import importlib
import pkgutil
_discovered_plugins = {}
for _finder, _name, _ispkg in pkgutil.iter_modules():
    if _name.startswith("pycalphad_"):
        _discovered_plugins[_name] = importlib.import_module(_name)

# Keep "from pycalphad import *" exporting what it did before the lazy imports
__all__ = sorted({_k for _k in globals() if not _k.startswith('_')} | set(_LAZY_IMPORTS))
