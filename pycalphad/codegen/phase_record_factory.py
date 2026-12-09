import pycalphad.variables as v
from pycalphad.codegen.sympydiff_utils import BuildFunctionsResult, _graph_functions_for
from pycalphad.core.utils import get_pure_elements, unpack_species, \
    extract_parameters, get_state_variables
from pycalphad.core.phase_rec import PhaseRecord
from pycalphad.core.constraints import build_constraints
from pycalphad.model import Model
from itertools import repeat
import numpy as np

class PhaseRecordFactory(object):
    def __init__(self, dbf, comps, state_variables, models, parameters=None):
        self.comps = sorted(unpack_species(dbf, comps))
        self.pure_elements = get_pure_elements(dbf, comps)
        self.nonvacant_elements = sorted([x for x in self.pure_elements if x != 'VA'])
        self.molar_masses = np.array([dbf.refstates[x]['mass'] for x in self.nonvacant_elements], dtype='float')
        parameters = parameters if parameters is not None else {}
        self.models = models
        self.state_variables = sorted(get_state_variables(models=models, conds=state_variables), key=str)
        self.param_symbols, self.param_values = extract_parameters(parameters)

        if len(self.param_values.shape) > 1:
            self.param_values = self.param_values[0]

    def update_parameters(self, parameters):
        new_param_symbols, new_param_values = extract_parameters(parameters)
        if len(new_param_values.shape) > 1:
            new_param_values = new_param_values[0]
        if new_param_symbols != self.param_symbols:
            raise ValueError('Parameter symbol mismatch')
        self.param_values[:] = new_param_values

    # Caches are per instance (they used to be global LRU caches of 128 entries keyed by instance,
    # which thrashed for many phases and elements). They hold compiled functions and are not pickled.
    _CACHES = ('_constraints_cache', '_moles_cache', '_moles_terms_cache', '_property_cache', '_phase_record_cache')

    def __getstate__(self):
        return {k: val for k, val in self.__dict__.items() if k not in self._CACHES}

    def _cache(self, name):
        cache = self.__dict__.get(name)
        if cache is None:
            cache = self.__dict__.setdefault(name, {})
        return cache

    def get_phase_constraints(self, phase_name):
        cache = self._cache('_constraints_cache')
        cfuncs = cache.get(phase_name)
        if cfuncs is None:
            mod = self.models[phase_name]
            cfuncs = cache.setdefault(phase_name, build_constraints(mod, self.state_variables + mod.site_fractions,
                                                                    parameters=self.param_symbols))
        return cfuncs

    def get_phase_formula_moles_element(self, phase_name, element_name, per_formula_unit=True,
                                        include_grad=True, include_hess=True):
        cache = self._cache('_moles_cache')
        key = (phase_name, element_name, per_formula_unit)
        funcs = cache.get(key)
        if funcs is None:
            mod = self.models[phase_name]
            # TODO: In principle, we should also check for undefs in mod.moles()
            funcs = cache.setdefault(key, _graph_functions_for(self._moles(phase_name, element_name, per_formula_unit),
                                                               self.state_variables + mod.site_fractions,
                                                               parameters=self.param_symbols))
        return BuildFunctionsResult(func=funcs.get('func'),
                                    grad=funcs.get('grad') if include_grad else None,
                                    hess=funcs.get('hess') if include_hess else None)

    def _moles(self, phase_name, element_name, per_formula_unit):
        "Model.moles(element_name, per_formula_unit) of a phase, reusing its site fractions across elements."
        mod = self.models[phase_name]
        species = v.Species(element_name)
        if type(mod).moles is not Model.moles or list(species.constituents.keys()) != [species.name]:
            return mod.moles(element_name, per_formula_unit=per_formula_unit)
        cache = self._cache('_moles_terms_cache')
        terms = cache.get(phase_name)
        if terms is None:
            terms = cache.setdefault(phase_name, mod._moles_terms())
        return Model._element_moles(species.name, per_formula_unit, terms)

    def get_phase_property(self, phase_name, property_name, include_grad=True, include_hess=True):
        cache = self._cache('_property_cache')
        key = (phase_name, property_name)
        funcs = cache.get(key)
        if funcs is None:
            mod = self.models[phase_name]
            out = getattr(mod, property_name)
            if out is None:
                raise AttributeError(f'Model property {property_name} is not defined')
            # Only force undefineds to zero if we're not overriding them
            undefs = {x for x in out.free_symbols if not isinstance(x, v.StateVariable)} - set(self.param_symbols)
            undef_vals = repeat(0., len(undefs))
            out = out.xreplace(dict(zip(undefs, undef_vals)))
            funcs = cache.setdefault(key, _graph_functions_for(out, tuple(self.state_variables + mod.site_fractions),
                                                               parameters=self.param_symbols))
        return BuildFunctionsResult(func=funcs.get('func'),
                                    grad=funcs.get('grad') if include_grad else None,
                                    hess=funcs.get('hess') if include_hess else None)

    def get_phase_formula_energy(self, phase_name):
        return self.get_phase_property(phase_name, 'G', include_grad=True, include_hess=True)

    def get(self, phase_name):
        cache = self._cache('_phase_record_cache')
        record = cache.get(phase_name)
        if record is None:
            record = cache.setdefault(phase_name, PhaseRecord(self, str(phase_name)))
        return record

    def keys(self):
        return self.models.keys()

    def values(self):
        return iter(self.get(k) for k in self.keys())

    def items(self):
        return zip(self.models.keys(), iter(self.get(k) for k in self.keys()))

    __getitem__ = get
