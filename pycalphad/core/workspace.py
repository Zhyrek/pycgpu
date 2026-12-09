import warnings
from collections import OrderedDict, Counter, defaultdict
from copy import copy
from pycalphad.property_framework.computed_property import JanssonDerivative, ModelComputedProperty
import pycalphad.variables as v
from pycalphad.core.utils import unpack_species, unpack_condition, unpack_phases, filter_phases, instantiate_models, \
    extract_parameters, get_state_variables
from pycalphad.core.cache import db_cache_get, db_cache_put
import pycalphad.core.cache as _db_cache
import threading
from pycalphad import calculate
from pycalphad.core.starting_point import starting_point
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.eqsolver import _solve_eq_at_conditions
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.solver import Solver, SolverBase
from pycalphad.core.light_dataset import LightDataset
from pycalphad.model import Model
import numpy as np
import numpy.typing as npt
from typing import Optional, Tuple, Type
from pycalphad.io.database import Database
from pycalphad.variables import Species, StateVariable
from pycalphad.core.conditions import Conditions, ConditionError
from pycalphad.property_framework import ComputableProperty, as_property
from pycalphad.property_framework.units import as_quantity, is_quantity, get_Q, get_ureg, to_display_units
from pycalphad.core.workspace_properties import FlatEquilibrium, compute_flat
from runtype import isa
from runtype.pytypes import Dict, List, Sequence, SumType, Mapping, NoneType
from typing import TypeVar



def _adjust_conditions(conds) -> OrderedDict[StateVariable, List[float]]:
    "Adjust conditions values to be in the implementation units of the quantity, and within the numerical limit of the solver."
    new_conds = OrderedDict()
    minimum_composition = 1e-10
    for key, value in sorted(conds.items(), key=str):
        key = as_property(key)
        # If conditions have units, convert to impl units and strip them
        if is_quantity(value):
            value = value.to(key.implementation_units).magnitude
        if isinstance(key, v.MoleFraction):
            vals = unpack_condition(value)
            # "Zero" composition is a common pattern. Do not warn for that case.
            if np.any(np.logical_and(np.asarray(vals) < minimum_composition, np.asarray(vals) > 0)):
                warnings.warn(
                    f"Some specified compositions are below the minimum allowed composition of {minimum_composition}.")
            new_conds[key] = [min(max(val, minimum_composition), 1-minimum_composition) for val in vals]
        else:
            new_conds[key] = unpack_condition(value)
        if getattr(key, 'display_units', '') != '':
            new_conds[key] = get_Q()(new_conds[key], units=key.display_units).to(key.implementation_units)
    return new_conds

class ComponentList:
    @classmethod
    def cast_from(cls, s: Sequence[SumType([str, v.Component])]) -> "ComponentList":
        # no Database, so we don't get Species lookup support here, it's implemented in ComponentsField
        return v.unpack_components(s)

class ConstituentsList:
    @classmethod
    def cast_from(cls, s: Sequence) -> "ConstituentsList":
        return sorted(Species.cast_from(x) for x in s)

class PhaseList:
    @classmethod
    def cast_from(cls, s: SumType([str, Sequence[str]])) -> "PhaseList":
        if isinstance(s, str):
            s = [s]
        return sorted(PhaseName.cast_from(x) for x in s)

class PhaseName:
    @classmethod
    def cast_from(cls, s: str) -> "PhaseName":
        return s.upper()

class ConditionValue:
    @classmethod
    def cast_from(cls, value: SumType([float, Sequence[float]])) -> "ConditionValue":
        return unpack_condition(value)

class ConditionKey:
    @classmethod
    def cast_from(cls, key: SumType([str, StateVariable])) -> "ConditionKey":
        return as_property(key)

class TypedField:
    """
    A descriptor for managing attributes with specific types in a class, supporting automatic type coercion and default values.
    This class is designed to be used in scenarios (like `Workspace`) where one needs to implement an observer pattern. It enables the tracking of changes in attribute values and notifies dependent attributes of any updates.
    """

    def __init__(self, default_factory=None, depends_on=None, fast_type=None):
        """
        Attributes
        ----------
        default_factory : callable, optional
            A callable that returns the default value of the attribute when no initial value is provided.
        depends_on : list of str, optional
            A list of attribute names, from the parent object, that the current attribute depends on. Changes to these attributes will trigger updates to the current attribute.
        """
        self.default_factory = default_factory
        self.depends_on = depends_on
        self.fast_type = fast_type

    def __set_name__(self, owner, name):
        "Initializes the attribute, determining its private and public names and registering dependency callbacks if necessary."
        self.type = owner.__annotations__.get(name, None)
        self.public_name = name
        self.private_name = '_' + name
        if self.depends_on is not None:
            for dependency in self.depends_on:
                owner._callbacks[dependency].append(self.on_dependency_update)

    def _set_raw(self, obj, value):
        oldval = getattr(obj, self.private_name, None)
        setattr(obj, self.private_name, value)
        if not obj._suspend_dependency_updates:
            for cb in obj._callbacks[self.public_name]:
                cb(obj, self.public_name, oldval, value)

    def __set__(self, obj, value):
        "Sets the value of the attribute in an object, handling type coercion via the `cast_from` method if the direct assignment isn't possible. It raises `TypeError` if coercion fails."
        if value is None and self.default_factory is not None:
            value = self.default_factory(obj)
        elif value is not None and self.type != NoneType:
            if not (self.fast_type is not None and isinstance(value, self.fast_type)):
                if not isa(value, self.type):
                    value = self.type.cast_from(value)
        self._set_raw(obj, value)

    def __get__(self, obj, objtype=None):
        "Retrieves the value of the attribute, initializing it with default_factory if it hasn't been set before."
        if not hasattr(obj, self.private_name):
            if self.default_factory is not None:
                default_value = self.default_factory(obj)
                setattr(obj, self.private_name, default_value)
        return getattr(obj, self.private_name)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        "A callback method that can be overridden to define custom behavior when a dependent attribute is updated."
        if obj._suspend_dependency_updates:
            return

class ComponentsField(TypedField):
    def __init__(self, depends_on=None):
        get_pure_element_components = lambda obj: sorted(v.unpack_components(sorted(x for x in obj.database.elements if x != '/-'), obj.database))
        super().__init__(default_factory=get_pure_element_components, depends_on=depends_on)

    def __set__(self, obj, value):
        if value is None:
            comps = self.default_factory(obj)
        else:
            comps = sorted(v.unpack_components(value, obj.database))
        self._set_raw(obj, comps)

    def __get__(self, obj, objtype=None):
        getobj = super().__get__(obj, objtype=objtype)
        return list(getobj)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self.__set__(obj, self.default_factory(obj))

class ConstituentsField(TypedField):
    def __init__(self, depends_on=None):
        super().__init__(default_factory=lambda obj: sorted(unpack_species(obj.database, sorted(x.name for x in obj.database.species if x.name != '/-'))),
                         depends_on=depends_on)
    def __set__(self, obj, value):
        if value is None:
            constituents = self.default_factory(obj)
        else:
            constituents = sorted(unpack_species(obj.database, value))
        self._set_raw(obj, constituents)

    def __get__(self, obj, objtype=None):
        getobj = super().__get__(obj, objtype=objtype)
        return list(getobj)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self.__set__(obj, unpack_species(obj.database, obj.components))

class PhasesField(TypedField):
    def __init__(self, depends_on=None):
        super().__init__(default_factory=lambda obj: filter_phases(obj.database, obj.components),
                         depends_on=depends_on)
    def __set__(self, obj, value):
        if value is None:
            phases = self.default_factory(obj)
        else:
            phases = sorted(PhaseName.cast_from(x) for x in unpack_phases(value))
        self._set_raw(obj, phases)

    def __get__(self, obj, objtype=None):
        getobj = super().__get__(obj, objtype=objtype)
        return filter_phases(obj.database, obj.components, getobj)


class _DictProxy:
    __slots__ = ('_field', '_obj')

    def __init__(self, field, obj):
        self._field = field
        self._obj = obj

    def unwrap(self):
        return TypedField.__get__(self._field, self._obj)

    def __getattr__(self, name):
        getobj = TypedField.__get__(self._field, self._obj)
        if getobj is self:
            raise ValueError('Proxy object points to itself')
        return getattr(getobj, name)

    def __getitem__(self, item):
        return TypedField.__get__(self._field, self._obj).get(item)

    def __iter__(self):
        return TypedField.__get__(self._field, self._obj).__iter__()

    def __setitem__(self, item, value):
        # we are careful not to mutate the original, by making a copy; if we don't, it will break cache invalidation
        conds = copy(TypedField.__get__(self._field, self._obj))
        conds[item] = value
        self._field.__set__(self._obj, conds)

    def update(self, new_conds):
        # we are careful not to mutate the original, by making a copy; if we don't, it will break cache invalidation
        conds = copy(TypedField.__get__(self._field, self._obj))
        conds.update(new_conds)
        self._field.__set__(self._obj, conds)

    def __delitem__(self, item):
        # we are careful not to mutate the original, by making a copy; if we don't, it will break cache invalidation
        conds = copy(TypedField.__get__(self._field, self._obj))
        del conds[item]
        self._field.__set__(self._obj, conds)

    def __len__(self):
        return len(TypedField.__get__(self._field, self._obj))

    def __str__(self):
        return str(TypedField.__get__(self._field, self._obj))

    def __repr__(self):
        return repr(TypedField.__get__(self._field, self._obj))


class DictField(TypedField):
    def get_proxy(self, obj):
        return _DictProxy(self, obj)

    def __get__(self, obj, objtype=None):
        return _DictProxy(self, obj)

class ConditionsField(DictField):
    def __set__(self, obj, value):
        conds = Conditions(obj)
        if value is not None:
            for k, val in value.items():
                conds[k] = val
        self._set_raw(obj, conds)

class ModelsField(DictField):
    def __init__(self, depends_on=None):
        super().__init__(default_factory=self._build_default_models, depends_on=depends_on)

    @staticmethod
    def _build_default_models(obj):
        return ModelsField._get_or_build_models(obj, None)

    @staticmethod
    def _get_or_build_models(obj, model_spec):
        dbf = obj.database
        comps = obj.components
        phases = obj.phases
        raw_params = obj.parameters.unwrap()
        if raw_params is None:
            raw_params = {}
        if (model_spec is None or isinstance(model_spec, type)) and _db_cache.DATABASE_CACHE_ENABLED:
            # The per-Database cache keeps template Models, which are never handed out:
            # each Workspace gets private copies (sharing the immutable expressions), so
            # editing a Workspace's Model in place affects that Workspace only.
            model_cls = Model if model_spec is None else model_spec
            param_syms = tuple(extract_parameters(raw_params)[0]) if raw_params else ()
            cache_key = (tuple(comps), tuple(phases), model_cls, param_syms)
            templates = db_cache_get(dbf, 'models', cache_key)
            if templates is None:
                templates = instantiate_models(dbf, comps, phases, model=model_cls, parameters=raw_params)
                db_cache_put(dbf, 'models', cache_key, templates)
            obj._models_cache_key = cache_key
            models = {name: mod._private_copy() if isinstance(mod, Model) else mod
                      for name, mod in templates.items()}
        else:
            obj._models_cache_key = None
            models = instantiate_models(dbf, comps, phases, model=model_spec, parameters=raw_params)
        obj._watch_models(models)
        return models

    def __set__(self, obj, value):
        # Unwrap proxy objects before being stored
        if hasattr(value, 'unwrap'):
            value = value.unwrap()
        try:
            # Expand specified Model type into a dict of instances
            value = self._get_or_build_models(obj, value)
            self._set_raw(obj, value)
        except AttributeError:
            obj._models_cache_key = None
            self._set_raw(obj, None)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self.__set__(obj, None)

class PRFField(TypedField):
    def __init__(self, depends_on=None):
        def make_prf(obj):
            try:
                models_raw = obj.models.unwrap()
                raw_params = obj.parameters.unwrap()
                if raw_params is None:
                    raw_params = {}
                conds_raw = obj.conditions.unwrap()
                comps = obj.components
                models_cache_key = getattr(obj, '_models_cache_key', None)
                # A shared PhaseRecordFactory is only valid while this Workspace's Models are
                # unedited copies of the cached templates (an edit clears _models_cache_key),
                # and it is built from the templates, which nobody edits, because it compiles lazily.
                templates = db_cache_get(obj.database, 'models', models_cache_key) \
                    if (models_cache_key is not None and not raw_params and models_raw is not None) else None
                if templates is not None and templates.keys() == models_raw.keys():
                    state_vars_key = tuple(sorted(
                        get_state_variables(models=models_raw, conds=conds_raw), key=str
                    ))
                    # PhaseRecordFactory builds its PhaseRecords lazily, so it is not shared between threads
                    prf_key = (models_cache_key, state_vars_key, threading.get_ident())
                    cached_prf = db_cache_get(obj.database, 'prf', prf_key)
                    if cached_prf is not None:
                        obj._prf_cache_key = prf_key
                        return cached_prf
                    prf = PhaseRecordFactory(obj.database, comps, conds_raw,
                                             templates, parameters=raw_params)
                    db_cache_put(obj.database, 'prf', prf_key, prf)
                    obj._prf_cache_key = prf_key
                    return prf
                obj._prf_cache_key = None
                prf = PhaseRecordFactory(obj.database, comps, conds_raw,
                                         models_raw, parameters=raw_params)
                return prf
            except AttributeError:
                obj._prf_cache_key = None
                return None
        super().__init__(default_factory=make_prf, depends_on=depends_on, fast_type=PhaseRecordFactory)

    def __set__(self, obj, value):
        if value is not None:
            obj._prf_cache_key = None
        super().__set__(obj, value)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        # changes in conditions values (as opposed to keys) do not affect the PhaseRecordFactory
        if updated_attribute == 'conditions' and (old_val is not None) and \
            (list(old_val.keys()) == list(new_val.keys())):
            return
        self._set_raw(obj, self.default_factory(obj))

class SolverField(TypedField):
    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self._set_raw(obj, self.default_factory(obj))

class EquilibriumCalculationField(TypedField):
    def __get__(self, obj, objtype=None):
        if (not hasattr(obj, self.private_name)) or (getattr(obj, self.private_name) is None):
            try:
                default_value = obj.recompute()
            except AttributeError:
                default_value = None
            setattr(obj, self.private_name, default_value)
        return getattr(obj, self.private_name)

    def on_dependency_update(self, obj, updated_attribute, old_val, new_val):
        if obj._suspend_dependency_updates:
            return
        self._set_raw(obj, None)


def _identity(values):
    return values


def _needs_unit_conversion(prop):
    "The test to_display_units makes, without loading pint for a JanssonDerivative in default units"
    if type(prop) is JanssonDerivative and prop._display_units is None:
        # Its display and implementation units are str(Unit(numerator units) / Unit(denominator units))
        # of the respective units, so they are equal when the numerator's and denominator's are.
        num, den = prop.numerator, prop.denominator
        if getattr(num, 'implementation_units', '') == getattr(num, 'display_units', '') and \
                getattr(den, 'implementation_units', '') == getattr(den, 'display_units', ''):
            return False
    return getattr(prop, 'implementation_units', '') != getattr(prop, 'display_units', '')


def _vectorized_display_units(prop):
    """Converter from implementation to display units for whole arrays of prop values,
    or None when the conversion depends on each point's phases (e.g. per-mole to per-mass)."""
    if not _needs_unit_conversion(prop):
        return _identity
    implementation_units = getattr(prop, 'implementation_units', '')
    display_units = getattr(prop, 'display_units', '')
    ureg = get_ureg()
    try:
        impl_unit = ureg.Unit(implementation_units)
        disp_unit = ureg.Unit(display_units)
        if impl_unit.dimensionality != disp_unit.dimensionality:
            return None
    except Exception:
        return None
    Q = get_Q()
    return lambda values: Q(values, impl_unit).to(disp_unit).magnitude


# Defined to allow type checking for Model or its subclasses
ModelType = TypeVar('ModelType', bound=Model)

# TODO: enable converting v.X conditions for v.Component objects into
# LinearCombination conditions for components with more than one constituent

class Workspace:
    """
    Reactive equilibrium calculator.

    Workspace ties together a database, components, phases, and conditions
    into a single object that computes phase equilibria. It is reactive in the
    sense that modifying any input (e.g., changing components, phases, or
    conditions) automatically updates internal state enabling performant,
    interactive use.
    """
    _callbacks = defaultdict(lambda: [])
    database: Database = TypedField(lambda _: Database(), fast_type=Database)
    components: ComponentList = ComponentsField(depends_on=['database'])
    constituents: ConstituentsList = ConstituentsField(depends_on=['database', 'components'])
    phases: PhaseList = PhasesField(depends_on=['database', 'components'])
    conditions: Conditions = ConditionsField(lambda wks: Conditions(wks), depends_on=['components', 'models'])
    verbose: bool = TypedField(lambda _: False, fast_type=bool)
    models: Mapping[PhaseName, ModelType] = ModelsField(depends_on=['phases', 'parameters'])
    parameters: SumType([NoneType, Dict]) = DictField(lambda _: OrderedDict(), fast_type=dict)
    phase_record_factory: Optional[PhaseRecordFactory] = PRFField(depends_on=['phases', 'conditions', 'models', 'parameters'])
    calc_opts: SumType([NoneType, Dict]) = DictField(lambda _: OrderedDict(), fast_type=dict)
    solver: SolverBase = SolverField(lambda obj: Solver(verbose=obj.verbose), depends_on=['verbose'], fast_type=SolverBase)
    # eq is set by a callback in the EquilibriumCalculationField (TypedField)
    eq: Optional[LightDataset] = EquilibriumCalculationField(depends_on=['phase_record_factory', 'conditions', 'calc_opts', 'solver'], fast_type=LightDataset)

    def __init__(self, *args, **kwargs):
        self._suspend_dependency_updates = True
        self._eq = None # manually initialized since we don't initialize the public name 'eq' (see below)
        # Assume positional arguments are specified in class typed-attribute definition order
        for arg, attrname in zip(args, ['database', 'components', 'phases', 'conditions']):
            kwargs[attrname] = arg
        attributes = list(Workspace.__annotations__.keys())
        # avoid unnecessary work by initializing in a graph-optimal order (least-dependent first)
        # don't include 'eq' in the init order to avoid an expensive code path in the partially initialized case
        init_order = ['database', 'verbose', 'parameters', 'calc_opts', 'solver',
                      'components', 'constituents', 'phases', 'models', 'conditions', 'phase_record_factory']
        for kwarg_name in init_order:
            if kwarg_name in kwargs.keys():
                setattr(self, kwarg_name, kwargs[kwarg_name])
            else:
                # trigger default constructor (which is allowed to fail)
                getattr(self, kwarg_name)
        for kwarg_name, kwarg_val in kwargs.items():
            if kwarg_name in init_order:
                continue
            if kwarg_name not in attributes:
                raise ValueError(f'{kwarg_name} is not a Workspace attribute')
            setattr(self, kwarg_name, kwarg_val)
        self._suspend_dependency_updates = False

    def _watch_models(self, models):
        "Listen to edits of these Models (see Model._mark_edited)."
        if not models:
            return
        for mod in models.values():
            if isinstance(mod, Model):
                mod._add_edit_listener(self._on_model_edited)

    def _on_model_edited(self, model):
        """
        One of this Workspace's Models was edited in place: rebuild the PhaseRecordFactory
        from the current Models, which also discards the starting grid and the results.
        Shared (cached) objects are no longer used, since they describe the unedited Models.
        """
        models = self.__dict__.get('_models')
        if not models or not any(mod is model for mod in models.values()):
            return
        self._models_cache_key = None
        self._prf_cache_key = None
        if '_phase_record_factory' in self.__dict__:
            field = Workspace.__dict__['phase_record_factory']
            field._set_raw(self, field.default_factory(self))

    def recompute(self):
        # Assumes implementation units from this point
        conds_raw = self.conditions.unwrap()
        unitless_conds = OrderedDict(conds_raw.items(units='implementation_units'))
        str_conds = OrderedDict((str(key), value) for key, value in unitless_conds.items())
        local_conds = {key: value
                       for key, value in unitless_conds.items()
                       if getattr(key, 'phase_name', None) is not None}
        prf = self.phase_record_factory
        raw_params = self.parameters.unwrap()
        if raw_params is None:
            raw_params = {}
        state_variables = prf.state_variables
        prf.update_parameters(raw_params)

        # 'calculate' accepts conditions through its keyword arguments
        calc_opts_raw = self.calc_opts.unwrap()
        grid_opts = calc_opts_raw.copy() if calc_opts_raw is not None else {}
        statevar_strings = [str(x) for x in state_variables]
        statevar_set = set(statevar_strings)
        grid_opts.update({key: value for key, value in str_conds.items() if key in statevar_set})

        if 'pdens' not in grid_opts:
            grid_opts['pdens'] = 60

        grid = None
        grid_cache_key = None
        prf_cache_key = getattr(self, '_prf_cache_key', None)
        if (prf_cache_key is not None and not raw_params and not local_conds
                and 'points' not in grid_opts and 'sampler' not in grid_opts):
            try:
                sv_key = tuple(
                    (k, np.asarray(grid_opts[k], dtype=np.float64).tobytes(), np.asarray(grid_opts[k]).shape)
                    for k in statevar_strings if k in grid_opts
                )
                extra_opts = tuple(sorted(
                    (k, val) for k, val in grid_opts.items() if k not in statevar_set
                ))
                hash(extra_opts)
                grid_cache_key = (prf_cache_key, sv_key, extra_opts)
                grid = db_cache_get(self.database, 'grid', grid_cache_key)
            except TypeError:
                grid_cache_key = None

        if grid is None:
            grid = calculate(self.database, self.components, self.phases, model=self.models.unwrap(), fake_points=True,
                            phase_records=prf, output='GM', parameters=raw_params,
                            to_xarray=False, conditions=local_conds, **grid_opts)
            if grid_cache_key is not None:
                db_cache_put(self.database, 'grid', grid_cache_key, grid)
        properties = starting_point(unitless_conds, state_variables, prf, grid)
        return _solve_eq_at_conditions(properties, prf, grid,
                                       list(unitless_conds.keys()), state_variables,
                                       self.verbose, solver=self.solver)

    def _detect_phase_multiplicity(self):
        eq = self.eq
        cached = getattr(eq, '_multiplicity_cache', None)
        if cached is not None:
            return cached
        prf_keys = sorted(self.phase_record_factory.keys())
        prop_Phase_values = eq.Phase
        n_vert = prop_Phase_values.shape[-1]
        phase_2d = prop_Phase_values.reshape(-1, n_vert)
        if phase_2d.size == 0:
            multiplicity = {k: 0 for k in prf_keys}
        else:
            multiplicity = {k: int(np.count_nonzero(phase_2d == k, axis=1).max()) for k in prf_keys}
        eq._multiplicity_cache = multiplicity
        return multiplicity

    def _expand_property_arguments(self, args: Sequence[ComputableProperty], _multiplicity=None):
        "Mutates args"
        multiplicity = _multiplicity if _multiplicity is not None else self._detect_phase_multiplicity()
        indices_to_delete = []
        i = 0
        while i < len(args):
            if hasattr(args[i], 'phase_name') and args[i].phase_name == '*':
                indices_to_delete.append(i)
                phase_names = sorted(self.phase_record_factory.keys())
                additional_args = args[i].expand_wildcard(phase_names=phase_names)
                args.extend(additional_args)
            elif hasattr(args[i], 'sublattice_index') and args[i].sublattice_index == '*':
                # We need to resolve sublattice_index before species to ensure we
                # get the correct set of phase constituents for each sublattice
                indices_to_delete.append(i)
                sublattice_indices = sorted(set([x.sublattice_index for x in self.phase_record_factory[args[i].phase_name].variables]))
                additional_args = args[i].expand_wildcard(sublattice_indices=sublattice_indices)
                args.extend(additional_args)
            elif hasattr(args[i], 'species') and args[i].species.name == '*':
                indices_to_delete.append(i)
                internal_to_phase = hasattr(args[i], 'sublattice_index')
                if internal_to_phase:
                    components = [x.species for x in self.phase_record_factory[args[i].phase_name].variables
                                  if x.sublattice_index == args[i].sublattice_index]
                else:
                    components = [comp for comp in self.components if comp != v.Component('VA')]  # TODO: Special case for vacancy
                additional_args = args[i].expand_wildcard(components=components)
                args.extend(additional_args)
            elif isinstance(args[i], JanssonDerivative):
                numerator_args = [args[i].numerator]
                self._expand_property_arguments(numerator_args, _multiplicity=multiplicity)
                denominator_args = [args[i].denominator]
                self._expand_property_arguments(denominator_args, _multiplicity=multiplicity)
                if (len(numerator_args) > 1) or (len(denominator_args) > 1):
                    for n_arg in numerator_args:
                        for d_arg in denominator_args:
                            args.append(JanssonDerivative(n_arg, d_arg))
                    indices_to_delete.append(i)
            else:
                # This is a concrete ComputableProperty
                if hasattr(args[i], 'phase_name') and (args[i].phase_name is not None) \
                    and not ('#' in args[i].phase_name) and multiplicity[args[i].phase_name] > 1:
                    # Miscibility gap detected; expand property into multiple composition sets
                    additional_phase_names = [args[i].phase_name+'#'+str(multi_idx+1)
                                              for multi_idx in range(multiplicity[args[i].phase_name])]
                    indices_to_delete.append(i)
                    additional_args = args[i].expand_wildcard(phase_names=additional_phase_names)
                    args.extend(additional_args)
            i += 1

        # Watch deletion order! Indices will change as items are deleted
        for deletion_index in reversed(indices_to_delete):
            del args[deletion_index]

    @property
    def ndim(self) -> int:
        _ndim = 0
        for cond_val in self.conditions.values():
            if len(cond_val) > 1:
                _ndim += 1
        return _ndim

    def enumerate_composition_sets(self):
        eq = self.eq
        if eq is None:
            return
        prop_GM_values = eq.GM
        prop_Y_values = eq.Y
        prop_NP_values = eq.NP
        prop_Phase_values = eq.Phase
        prf = self.phase_record_factory
        conds_keys = [str(k) for k in eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
        coord_arrays = [np.asarray(eq.coords[b], dtype=np.float64) for b in conds_keys]
        state_variables = prf.state_variables
        str_state_variables = [str(k) for k in state_variables]
        sv_coord_pos = [conds_keys.index(k) if k in conds_keys else -1 for k in str_state_variables]
        sv_free_arrays = [None if pos >= 0 else eq.data_vars[k][1] for pos, k in zip(sv_coord_pos, str_state_variables)]
        n_sv = len(str_state_variables)

        for index in np.ndindex(prop_GM_values.shape):
            state_variable_values = np.empty(n_sv, dtype=np.float64)
            for sv_i in range(n_sv):
                pos = sv_coord_pos[sv_i]
                if pos >= 0:
                    state_variable_values[sv_i] = coord_arrays[pos][index[pos]]
                else:
                    state_variable_values[sv_i] = sv_free_arrays[sv_i][index]
            composition_sets = []
            phases_at_idx = prop_Phase_values[index]
            y_at_idx = prop_Y_values[index]
            np_at_idx = prop_NP_values[index]
            for phase_idx, phase_name in enumerate(phases_at_idx):
                if phase_name == '' or phase_name == '_FAKE_':
                    continue
                # phase_name can be a numpy.str_, which is different from the builtin str
                phase_record = prf[str(phase_name)]
                sfx = y_at_idx[phase_idx, :phase_record.phase_dof]
                phase_amt = np_at_idx[phase_idx]
                compset = CompositionSet(phase_record)
                compset.update(sfx, phase_amt, state_variable_values)
                composition_sets.append(compset)
            yield index, composition_sets

    def get_composition_sets(self):
        if self.ndim != 0:
            raise ConditionError('get_composition_sets() can only be used for point (0-D) calculations. Use enumerate_composition_sets() instead.')
        return next(self.enumerate_composition_sets())[1]

    @property
    def condition_axis_order(self):
        str_conds_keys = [str(k) for k in self.eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
        conds_keys = [None] * len(str_conds_keys)
        for k in self.conditions.keys():
            cond_idx = str_conds_keys.index(str(k))
            # unit-length dimensions will be 'squeezed' out
            if len(self.eq.coords[str(k)]) > 1:
                conds_keys[cond_idx] = k
        return [c for c in conds_keys if c is not None]

    def _statevar_values_flat(self):
        "(points, num_statevars) array of the state variable values enumerate_composition_sets uses"
        eq = self.eq
        conds_keys = [str(k) for k in eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
        grid_shape = eq.GM.shape
        size = eq.GM.size
        str_state_variables = [str(k) for k in self.phase_record_factory.state_variables]
        out = np.empty((size, len(str_state_variables)), dtype=np.float64)
        for sv_idx, sv in enumerate(str_state_variables):
            if sv in conds_keys:
                axis = conds_keys.index(sv)
                vals = np.asarray(eq.coords[sv], dtype=np.float64)
                bshape = [1] * len(grid_shape)
                bshape[axis] = vals.shape[0]
                out[:, sv_idx] = np.broadcast_to(vals.reshape(bshape), grid_shape).reshape(size)
            else:
                out[:, sv_idx] = np.asarray(eq.data_vars[sv][1], dtype=np.float64).reshape(size)
        return out

    def _flat_equilibrium(self):
        return FlatEquilibrium(self.eq, self.phase_record_factory, self._statevar_values_flat())

    def _compute_properties_flat(self, args, apply_display_units=True):
        """Values of each (expanded) property at every condition point, as arrays of shape (points,) + prop.shape.

        Common property types are computed for all points at once (bit-for-bit equal to the
        per-point path); the rest go through CompositionSets point by point.
        """
        eq = self.eq
        arr_size = eq.GM.size
        if arr_size == 0:
            return {}
        # Properties can compare equal while having different display units (v.T['degC'] == v.T['degF']).
        # The per-point path stores them under the first one's key and the last one's values; do the same.
        last_of_equal = {}
        for arg in args:
            last_of_equal[arg] = arg
        results = {}
        slow_args = {}
        flat = None
        for key, arg in last_of_equal.items():
            convert = _vectorized_display_units(arg) if apply_display_units else _identity
            if convert is None:
                slow_args[key] = arg
                continue
            if flat is None:
                flat = self._flat_equilibrium()
            res = compute_flat(flat, arg)
            if res is None:
                slow_args[key] = arg
                continue
            results[key] = np.asarray(convert(res), dtype=np.float64).reshape((arr_size,) + arg.shape)

        if slow_args:
            prop_MU_values = eq.MU
            str_conds_keys = [str(k) for k in eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
            conds_keys = [None] * len(str_conds_keys)
            for k in self.conditions.keys():
                cond_idx = str_conds_keys.index(str(k))
                conds_keys[cond_idx] = k
            convert_args = {}
            for key, arg in slow_args.items():
                results[key] = np.zeros((arr_size,) + arg.shape)
                convert_args[key] = apply_display_units and _needs_unit_conversion(arg)
            local_index = 0
            for index, composition_sets in self.enumerate_composition_sets():
                cur_conds = OrderedDict(zip(conds_keys,
                                            [np.asarray(eq.coords[b][a], dtype=np.float64)
                                            for a, b in zip(index, str_conds_keys)]))
                chemical_potentials = prop_MU_values[index]
                deltas_by_denominator = {}
                for key, arg in slow_args.items():
                    if type(arg) is JanssonDerivative and len(composition_sets) > 0:
                        # Same steps as JanssonDerivative.compute_property, sharing the
                        # (deterministic) deltas between derivatives with the same denominator
                        deltas = deltas_by_denominator.get(arg.denominator)
                        if deltas is None:
                            spec = Solver().get_system_spec(composition_sets, cur_conds)
                            state = spec.get_new_state(composition_sets)
                            state.chemical_potentials[:] = chemical_potentials
                            state.recompute(spec)
                            deltas = arg.denominator.jansson_deltas(spec, state)
                            deltas_by_denominator[arg.denominator] = deltas
                        values = arg.numerator.jansson_derivative(composition_sets, cur_conds, chemical_potentials, deltas)
                    else:
                        values = arg.compute_property(composition_sets, cur_conds, chemical_potentials)
                    if convert_args[key]:
                        values = to_display_units(values, composition_sets, arg)
                    results[key][local_index, ...] = values
                local_index += 1

        return {arg: results[arg] for arg in args}

    def get_dict(self, *args: Tuple[ComputableProperty]):
        args = list(map(as_property, args))
        self._expand_property_arguments(args)
        results = self._compute_properties_flat(args, apply_display_units=True)

        # roll the dimensions of the property arrays back up
        conds_shape = tuple(len(self.eq.coords[str(b)]) for b in self.condition_axis_order)
        for arg in results.keys():
            results[arg] = results[arg].reshape(conds_shape + arg.shape)

        return results

    def get(self, *args: Tuple[ComputableProperty]):
        result = list(self.get_dict(*args).values())
        if len(result) != 1:
            return result
        else:
            # For single properties, just return the result without wrapping in a list
            return result[0]

    def copy(self):
        new = copy(self)
        # The copy shares the Model objects; an edit to one must reach both Workspaces
        new._watch_models(new.__dict__.get('_models'))
        return new


def __getattr__(name):
    # Q_ used to be imported here; keep it importable without loading pint at import time
    if name == 'Q_':
        from pycalphad.property_framework.units import get_Q
        return get_Q()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
