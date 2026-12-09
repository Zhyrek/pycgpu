from .computed_property import as_property, ModelComputedProperty, JanssonDerivative
from .types import ComputableProperty, ConditionableComputableProperty, DifferentiableComputableProperty
from .metaproperties import DormantPhase, DrivingForce, IsolatedPhase, ReferenceState
from .tzero import T0
from .units import as_quantity


def __getattr__(name):
    if name == 'DimensionalityError':
        from . import units
        return units.DimensionalityError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + ['DimensionalityError'])


__all__ = sorted({_k for _k in globals() if not _k.startswith('_')} | {'DimensionalityError'})
