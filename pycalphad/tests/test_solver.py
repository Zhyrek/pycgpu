"""
Tests of the solver's internal caches and shortcuts: they must not change any result.
"""
import numpy as np
import pytest
from pycalphad import Model, equilibrium, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.minimizer import SystemSpecification, _clear_condition_svd_cache
from pycalphad.core.solver import Solver
from pycalphad.core.utils import instantiate_models
from pycalphad.tests.fixtures import load_database, select_database

ALCRNI_COMPS = ['AL', 'CR', 'NI', 'VA']


def _results(eq):
    return {k: np.asarray(eq[k].values) for k in ('GM', 'MU', 'NP', 'X', 'Y', 'Phase')}


def _assert_identical(a, b):
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@select_database("alcrni.tdb")
def test_solver_reused_across_condition_kinds_and_values(load_database):
    "A Solver reused for different kinds of conditions (cached system specifications) gives the same results as new Solvers"
    dbf = load_database()
    phases = list(dbf.phases)
    base = {v.T: 1273, v.P: 101325, v.N: 1}
    condition_sets = [
        {**base, v.X('AL'): 0.1, v.X('CR'): 0.1},
        {**base, v.X('AL'): 0.25, v.X('CR'): 0.05},
        {**base, v.X('CR'): 0.1, v.X('AL'): 0.1},  # same keys, other order
        {**base, v.W('AL'): 0.05, v.X('CR'): 0.1},  # mass fraction coefficients depend on the value
        {**base, v.W('AL'): 0.08, v.X('CR'): 0.1},
        {**base, v.MU('AL'): -80000, v.X('CR'): 0.1},  # fixed chemical potential
        {v.T: [1000, 1400], v.P: 101325, v.N: 1, v.X('AL'): [0.1, 0.2], v.X('CR'): 0.1},
    ]
    shared = Solver()
    for conds in condition_sets:
        fresh = _results(equilibrium(dbf, ALCRNI_COMPS, phases, conds, solver=Solver()))
        reused = _results(equilibrium(dbf, ALCRNI_COMPS, phases, conds, solver=shared))
        _assert_identical(fresh, reused)
    # A different system through the same Solver
    fresh = _results(equilibrium(dbf, ['AL', 'NI', 'VA'], phases, {**base, v.X('AL'): 0.2}, solver=Solver()))
    reused = _results(equilibrium(dbf, ['AL', 'NI', 'VA'], phases, {**base, v.X('AL'): 0.2}, solver=shared))
    _assert_identical(fresh, reused)


@select_database("alcrni.tdb")
def test_system_spec_plan_matches_uncached_spec(load_database):
    "get_system_spec (cached plan) builds the same SystemSpecification as the uncached code"
    dbf = load_database()
    models = instantiate_models(dbf, ALCRNI_COMPS, ['FCC_A1', 'LIQUID'])
    conds = {v.T: 1273.0, v.P: 101325.0, v.N: 1.0, v.X('AL'): 0.1, v.W('CR'): 0.05}
    prf = PhaseRecordFactory(dbf, ALCRNI_COMPS, sorted(conds.keys(), key=str), models)
    compsets = [CompositionSet(prf.get('FCC_A1')), CompositionSet(prf.get('LIQUID'))]
    compsets[1].fixed = True
    solver = Solver()
    for x_al in (0.1, 0.3, 0.1):
        conds[v.X('AL')] = x_al
        cached = solver.get_system_spec(compsets, conds)
        uncached = solver._build_system_spec(compsets, conds)
        for a, b in zip(cached.__getstate__(), uncached.__getstate__()):
            np.testing.assert_array_equal(a, b)


@select_database("alcrni.tdb")
def test_condition_decomposition_cache_is_independent_of_values(load_database):
    "The cached decomposition of the conditions is reused for other condition values without changing results"
    dbf = load_database()
    phases = list(dbf.phases)
    xs = (0.05, 0.15, 0.3)
    references = {}
    for x in xs:
        _clear_condition_svd_cache()
        references[x] = _results(equilibrium(dbf, ALCRNI_COMPS, phases,
                                             {v.T: 1273, v.P: 101325, v.N: 1, v.X('AL'): x, v.X('CR'): 0.1}))
    for x in reversed(xs):
        # the cache now holds the decomposition computed for another X(AL)
        _assert_identical(references[x], _results(equilibrium(dbf, ALCRNI_COMPS, phases,
                                                  {v.T: 1273, v.P: 101325, v.N: 1, v.X('AL'): x, v.X('CR'): 0.1})))


class _OwnMolesModel(Model):
    "A model with its own moles(), for which linearity is checked symbolically"
    def moles(self, species, per_formula_unit=False):
        return super().moles(species, per_formula_unit=per_formula_unit)


@pytest.mark.parametrize('model_class', [Model, _OwnMolesModel])
@select_database("KLiNdCl.tdb")
def test_formula_moles_linearity_detection(load_database, model_class):
    "The mole Hessians are only skipped when the moles are linear, and are then exactly zero"
    dbf = load_database()
    comps = ['K', 'ND', 'CL', 'VA']
    phases = ['IONIC_LIQUID', 'HALITE', 'K2NDCL5']
    models = instantiate_models(dbf, comps, phases, model=model_class)
    assert all(type(models[name]) is model_class for name in phases)
    prf = PhaseRecordFactory(dbf, comps, [v.N, v.P, v.T], models)
    assert not prf.get('IONIC_LIQUID')._formula_moles_are_linear()
    for phase_name in ('HALITE', 'K2NDCL5'):
        prx = prf.get(phase_name)
        assert prx._formula_moles_are_linear()
        num_dof = prx.num_statevars + prx.phase_dof
        dof = np.r_[1.0, 101325.0, 1000.0, np.linspace(0.3, 0.7, prx.phase_dof)]
        for comp_idx in range(len(prx.nonvacant_elements)):
            out = np.full((num_dof, num_dof), np.nan)
            prx.formulamole_hess(out, dof, comp_idx)
            assert np.all(out == 0) and not np.any(np.signbit(out))


class _CheckingSolver(Solver):
    "Checks that the CompositionSets the solver returns are consistent with their dof"
    def solve(self, composition_sets, conditions):
        result = super().solve(composition_sets, conditions)
        for compset in composition_sets:
            nsv = compset.phase_record.num_statevars
            dof = np.array(compset.dof)
            other = CompositionSet(compset.phase_record)
            other.update(dof[nsv:], compset.NP, dof[:nsv])
            assert other.energy == compset.energy
            np.testing.assert_array_equal(np.asarray(other.X), np.asarray(compset.X))
        self.num_checked = getattr(self, 'num_checked', 0) + 1
        return result


@pytest.mark.parametrize('max_iterations', [1000, 3])
@select_database("alcrni.tdb")
def test_composition_sets_updated_after_solve(load_database, max_iterations):
    "CompositionSets, updated once after the solver loop, match their final dof (also when the loop is cut short)"
    dbf = load_database()
    solver = _CheckingSolver(max_iterations=max_iterations)
    equilibrium(dbf, ALCRNI_COMPS, list(dbf.phases),
                {v.T: [1000, 1500], v.P: 101325, v.N: 1, v.X('AL'): [0.1, 0.3], v.X('CR'): 0.1}, solver=solver)
    assert solver.num_checked >= 4


class _HookedSpecification(SystemSpecification):
    "A Python hook makes the minimizer update the CompositionSets at every iteration, as it used to"
    def pre_solve_hook(self, state):
        return True


class _HookedSolver(Solver):
    def get_system_spec(self, composition_sets, conditions):
        spec = super().get_system_spec(composition_sets, conditions)
        return _HookedSpecification(*spec.__getstate__())


def _uniform_compset(phase_record, phase_amt, state_variables):
    sublattices = [y.sublattice_index for y in phase_record.variables]
    site_fractions = np.array([1.0 / sublattices.count(idx) for idx in sublattices])
    compset = CompositionSet(phase_record)
    compset.update(site_fractions, phase_amt, np.asarray(state_variables, dtype=float))
    return compset


@pytest.mark.parametrize('max_iterations', [1000, 30, 3])
@select_database("alcrni.tdb")
def test_deferred_composition_set_update_matches_per_iteration_update(load_database, max_iterations):
    "Updating the CompositionSets once after the loop gives the same state as updating them every iteration"
    import copy
    dbf = load_database()
    phases = ['FCC_A1', 'LIQUID', 'BCC_A2']
    models = instantiate_models(dbf, ALCRNI_COMPS, phases)
    conds = {v.N: 1.0, v.P: 101325.0, v.T: 1273.0, v.X('AL'): 0.1, v.X('CR'): 0.1}
    prf = PhaseRecordFactory(dbf, ALCRNI_COMPS, [v.N, v.P, v.T], models)
    compsets = [_uniform_compset(prf.get(name), 1.0 / len(phases), [1.0, 101325.0, 1273.0]) for name in phases]
    outcomes = []
    for solver in (Solver(max_iterations=max_iterations), _HookedSolver(max_iterations=max_iterations)):
        trial = copy.deepcopy(compsets)
        result = solver.solve(trial, conds)
        outcomes.append((result, trial))
    (r1, c1), (r2, c2) = outcomes
    assert r1.converged == r2.converged
    np.testing.assert_array_equal(r1.x, r2.x)
    np.testing.assert_array_equal(r1.chemical_potentials, r2.chemical_potentials)
    assert len(c1) == len(c2)
    for a, b in zip(c1, c2):
        assert a.phase_record.phase_name == b.phase_record.phase_name
        assert (a.NP, a.energy) == (b.NP, b.energy)
        np.testing.assert_array_equal(np.asarray(a.dof), np.asarray(b.dof))
        np.testing.assert_array_equal(np.asarray(a.X), np.asarray(b.X))


@select_database("alcrni.tdb")
def test_solver_threads_give_identical_results(load_database):
    "Solving the points of a calculation in several threads (opt-in) gives the same results as one thread"
    dbf = load_database()
    conds = {v.T: [1000, 1300, 1600], v.P: 101325, v.N: 1,
             v.X('AL'): np.linspace(0.02, 0.4, 7), v.X('CR'): np.linspace(0.02, 0.4, 7)}
    serial = _results(equilibrium(dbf, ALCRNI_COMPS, list(dbf.phases), conds, solver=Solver()))
    threaded = _results(equilibrium(dbf, ALCRNI_COMPS, list(dbf.phases), conds, solver=Solver(num_threads=4)))
    _assert_identical(serial, threaded)
    # points skipped because sum(X) > 1 are among them
    assert np.any(np.isnan(serial['GM'])) and np.any(np.isfinite(serial['GM']))


class _FailingSolver(Solver):
    def solve(self, composition_sets, conditions):
        if float(conditions[v.X('AL')]) > 0.2:
            raise RuntimeError('solver failure')
        return super().solve(composition_sets, conditions)


@select_database("alcrni.tdb")
def test_solver_threads_propagate_errors(load_database):
    "An error while solving a point in a worker thread is raised to the caller"
    dbf = load_database()
    conds = {v.T: 1300, v.P: 101325, v.N: 1, v.X('AL'): np.linspace(0.02, 0.3, 10), v.X('CR'): 0.1}
    with pytest.raises(RuntimeError, match='solver failure'):
        equilibrium(dbf, ALCRNI_COMPS, list(dbf.phases), conds, solver=_FailingSolver(num_threads=3))
