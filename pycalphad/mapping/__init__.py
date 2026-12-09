from pycalphad.mapping.strategy.tieline_strategy import TielineStrategy, BinaryStrategy, TernaryStrategy
from pycalphad.mapping.strategy.isopleth_strategy import IsoplethStrategy
from pycalphad.mapping.strategy.step_strategy import StepStrategy

# The plotting functions pull in matplotlib, so they are imported on first use (PEP 562).
_LAZY_PLOTTING = ('plot_binary', 'plot_ternary', 'plot_isopleth', 'plot_step')
_LAZY_SUBMODULES = ('plotting', 'compat_api')


def __getattr__(name):
    if name in _LAZY_PLOTTING or name in _LAZY_SUBMODULES:
        from importlib import import_module
        mod = import_module('pycalphad.mapping.' + ('plotting' if name in _LAZY_PLOTTING else name))
        val = getattr(mod, name) if name in _LAZY_PLOTTING else mod
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals().keys()) | set(_LAZY_PLOTTING) | set(_LAZY_SUBMODULES))


__all__ = sorted({_k for _k in globals() if not _k.startswith('_')} | set(_LAZY_PLOTTING) | set(_LAZY_SUBMODULES))
