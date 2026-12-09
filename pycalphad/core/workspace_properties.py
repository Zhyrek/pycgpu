"""
Vectorized evaluation of common properties over a solved Workspace.

``Workspace.get`` evaluates each property point by point: it builds CompositionSets for
every condition point and calls ``compute_property`` on them. For the common property
types, this module computes the same values for all points at once from the flattened
equilibrium arrays. Each function reproduces the per-point arithmetic exactly (same
compiled kernels, same operand order, same summation order), so results are
bit-for-bit identical; it returns None, or marks rows, where it cannot guarantee that,
and the caller then uses the per-point path.
"""
import numpy as np
import pycalphad.variables as v
from pycalphad.property_framework.computed_property import ModelComputedProperty

# np.sum over a list (as ModelComputedProperty.compute_property does) adds left to right
# for up to 7 terms and switches to pairwise summation from 8 terms on.
_MAX_SEQUENTIAL_TERMS = 7

_STATE_VARIABLE_TYPES = (v.TemperatureType, v.PressureType, v.SystemMolesType)


class FlatEquilibrium:
    """Flattened view of ``Workspace.eq`` with lazily built per-phase arrays.

    Mirrors ``Workspace.enumerate_composition_sets``: a vertex holds a CompositionSet
    when its phase name is neither '' nor '_FAKE_'; StateVariable.filtered() further
    drops CompositionSets with NP == 0 (they are never 'fixed' there).
    """
    def __init__(self, eq, prf, statevar_values):
        self.prf = prf
        self.size = eq.GM.size
        n_vert = eq.Phase.shape[-1]
        self.n_vert = n_vert
        self.phase = eq.Phase.reshape(self.size, n_vert)
        self.NP = eq.NP.reshape(self.size, n_vert)
        self.Y = eq.Y.reshape(self.size, n_vert, -1)
        self.MU = eq.MU.reshape(self.size, -1)
        # (size, num_statevars), the values enumerate_composition_sets passes to CompositionSet.update
        self.statevars = statevar_values
        self.active = (self.phase != '') & (self.phase != '_FAKE_')
        self.stable = self.active & (self.NP != 0)
        self.any_active = self.active.any(axis=1)
        self.num_active = self.active.sum(axis=1)
        self.phase_names = sorted({str(p) for p in np.unique(self.phase[self.active])})
        self._phase_dof = {}
        self._phase_X = {}

    def phase_dof(self, phase_name):
        "(rows, verts, dof) of every vertex holding phase_name; dof rows are CompositionSet.dof"
        res = self._phase_dof.get(phase_name)
        if res is None:
            rows, verts = np.nonzero(self.active & (self.phase == phase_name))
            phase_record = self.prf[phase_name]
            n_sv = self.statevars.shape[1]
            dof = np.empty((rows.shape[0], n_sv + phase_record.phase_dof))
            dof[:, :n_sv] = self.statevars[rows]
            dof[:, n_sv:] = self.Y[rows, verts, :phase_record.phase_dof]
            res = (rows, verts, dof)
            self._phase_dof[phase_name] = res
        return res

    def vertex_model_values(self, attr_bytes):
        "(size, n_vert) array of PhaseRecord.prop(attr) per CompositionSet; NaN elsewhere"
        out = np.full((self.size, self.n_vert), np.nan)
        for phase_name in self.phase_names:
            rows, verts, dof = self.phase_dof(phase_name)
            vals = np.empty(rows.shape[0])
            self.prf[phase_name].prop_2d(vals, dof, attr_bytes)
            out[rows, verts] = vals
        return out

    def vertex_X(self):
        "(size, n_vert, n_el) array of CompositionSet.X; NaN where there is no CompositionSet"
        res = self._phase_X.get(None)
        if res is None:
            n_el = len(self.prf.nonvacant_elements)
            res = np.full((self.size, self.n_vert, n_el), np.nan)
            for phase_name in self.phase_names:
                rows, verts, dof = self.phase_dof(phase_name)
                phase_record = self.prf[phase_name]
                col = np.empty(rows.shape[0])
                for el_idx in range(n_el):
                    phase_record.mass_obj_2d(col, dof, el_idx)
                    res[rows, verts, el_idx] = col
            self._phase_X[None] = res
        return res

    def nth_of_phase(self, mask, phase_name, multiplicity):
        "Boolean (size, n_vert): the multiplicity-th vertex of phase_name among vertices in mask"
        is_phase = mask & (self.phase == phase_name)
        return is_phase & (np.cumsum(is_phase, axis=1) == multiplicity)


def _sequential_sum(terms, mask):
    """Sum terms[:, j] over the j where mask is set, left to right; NaN where mask is empty."""
    res = np.full(terms.shape[0], np.nan)
    started = np.zeros(terms.shape[0], dtype=bool)
    for j in range(terms.shape[1]):
        m = mask[:, j]
        t = terms[:, j]
        res = np.where(m & started, res + t, np.where(m, t, res))
        started |= m
    return res


def _from_zero_sum(terms, mask):
    """result = 0; result += terms[:, j] for the j where mask is set; NaN where mask is empty."""
    res = np.zeros(terms.shape[0])
    for j in range(terms.shape[1]):
        res = np.where(mask[:, j], res + terms[:, j], res)
    res[~mask.any(axis=1)] = np.nan
    return res


def _pick(values, selected):
    "values[i, j] at the selected j of each row (at most one per row), NaN for rows with none"
    res = np.full(values.shape[0], np.nan)
    rows, verts = np.nonzero(selected)
    res[rows] = values[rows, verts]
    return res


def compute_flat(flat: FlatEquilibrium, prop):
    """Values of prop at every point (implementation units), or None to use the per-point path."""
    prop_type = type(prop)
    if prop_type is ModelComputedProperty:
        return _model_computed_property(flat, prop)
    if prop_type is v.PhaseFraction:
        selected = flat.nth_of_phase(flat.stable, prop.phase_name_without_suffix, prop.multiplicity)
        # result = NaN; result = 0.0; result += NP
        return 0.0 + _pick(flat.NP, selected)
    if prop_type is v.MoleFraction:
        return _mole_fraction(flat, prop)
    if prop_type is v.MassFraction:
        return _mass_fraction(flat, prop)
    if prop_type is v.ChemicalPotential:
        return _chemical_potential(flat, prop)
    if prop_type is v.SiteFraction:
        return _site_fraction(flat, prop)
    if prop_type in _STATE_VARIABLE_TYPES:
        state_variables = flat.prf.state_variables
        if prop not in state_variables:
            return None
        res = flat.statevars[:, state_variables.index(prop)].copy()
        res[~flat.any_active] = np.nan
        return res
    return None


def _model_computed_property(flat, prop):
    attr_bytes = prop.model_attr_name.encode('utf-8')
    if prop.phase_name is None:
        # np.sum([compset.NP * value for compset in compsets]); NaN without compsets
        if np.any(flat.num_active > _MAX_SEQUENTIAL_TERMS):
            return None
        values = flat.vertex_model_values(attr_bytes)
        return _sequential_sum(flat.NP * values, flat.active)
    tokens = prop.phase_name.split('#')
    multiplicity = int(tokens[1]) if len(tokens) > 1 else 1
    # the multiplicity-th CompositionSet of the phase, counting those with NP == 0
    selected = flat.nth_of_phase(flat.active, tokens[0], multiplicity)
    res = np.full(flat.size, np.nan)
    if tokens[0] not in flat.phase_names:
        return res
    rows, verts, dof = flat.phase_dof(tokens[0])
    vals = np.empty(rows.shape[0])
    flat.prf[tokens[0]].prop_2d(vals, dof, attr_bytes)
    keep = selected[rows, verts]
    res[rows[keep]] = vals[keep]
    return res


def _element_index(flat, prop):
    try:
        return flat.prf.nonvacant_elements.index(str(prop.species))
    except ValueError:
        return None


def _mole_fraction(flat, prop):
    el_idx = _element_index(flat, prop)
    if el_idx is None:
        return None
    X = flat.vertex_X()[:, :, el_idx]
    if prop.phase_name is None:
        # result = 0; result += NP * X over CompositionSets with NP != 0
        return _from_zero_sum(flat.NP * X, flat.stable)
    selected = flat.nth_of_phase(flat.stable, prop.phase_name_without_suffix, prop.multiplicity)
    return 0.0 + _pick(X, selected)


def _mass_fraction(flat, prop):
    el_idx = _element_index(flat, prop)
    if el_idx is None:
        return None
    X = flat.vertex_X()
    masses = flat.prf.molar_masses
    if any(not np.array_equal(flat.prf[p].molar_masses, masses) for p in flat.phase_names):
        return None
    n_el = X.shape[2]
    if prop.phase_name is None:
        mask = flat.stable
        weight = flat.NP
    else:
        mask = flat.nth_of_phase(flat.stable, prop.phase_name_without_suffix, prop.multiplicity)
        weight = None
    numerator = np.zeros(flat.size)
    normalizer = np.zeros(flat.size)
    for j in range(flat.n_vert):
        m = mask[:, j]
        if weight is None:
            num_term = masses[el_idx] * X[:, j, el_idx]
        else:
            num_term = weight[:, j] * masses[el_idx] * X[:, j, el_idx]
        numerator = np.where(m, numerator + num_term, numerator)
        for n_idx in range(n_el):
            if weight is None:
                norm_term = masses[n_idx] * X[:, j, n_idx]
            else:
                norm_term = weight[:, j] * masses[n_idx] * X[:, j, n_idx]
            normalizer = np.where(m, normalizer + norm_term, normalizer)
    numerator[~mask.any(axis=1)] = np.nan
    with np.errstate(divide='ignore', invalid='ignore'):
        return numerator / normalizer


def _chemical_potential(flat, prop):
    el_indices = []
    for el, multiplicity in prop.species.constituents.items():
        try:
            el_indices.append((flat.prf.nonvacant_elements.index(el), multiplicity))
        except ValueError:
            return None
    res = np.zeros(flat.size)
    for el_idx, multiplicity in el_indices:
        res += multiplicity * flat.MU[:, el_idx]
    res[~flat.any_active] = np.nan
    return res


def _site_fraction(flat, prop):
    phase_name = prop.phase_name_without_suffix
    selected = flat.nth_of_phase(flat.stable, phase_name, prop.multiplicity)
    if phase_name not in flat.phase_names:
        return np.full(flat.size, np.nan)
    phase_record = flat.prf[phase_name]
    try:
        sitefrac_idx = phase_record.variables.index(prop._self_without_suffix)
    except ValueError:
        return None
    n_sv = flat.statevars.shape[1]
    rows, verts, dof = flat.phase_dof(phase_name)
    res = np.full(flat.size, np.nan)
    keep = selected[rows, verts]
    res[rows[keep]] = 0.0 + dof[keep, n_sv + sitefrac_idx]
    return res
