"""
Tests for the cached sample grid behind the mapping global-minimum check
(pycalphad/mapping/_global_min_cache.py). The fast path must give exactly what the
calculate()-based path gives, for any conditions, parameters and thread count.
"""
import gc
import weakref

import numpy as np
import pytest

from pycalphad import Database, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.utils import instantiate_models
from pycalphad.mapping import StepStrategy
import pycalphad.mapping._global_min_cache as gmc
import pycalphad.mapping.zpf_equilibrium as zeq
from pycalphad.mapping.starting_points import point_from_equilibrium
from pycalphad.tests.fixtures import select_database, load_database

ALCRNI_COMPS = ['AL', 'CR', 'NI', 'VA']


def _system_info(dbf, comps, phases, models=None, prf=None, parameters=None):
    models = models if models is not None else instantiate_models(dbf, comps, phases, parameters=parameters)
    if prf is None:
        prf = PhaseRecordFactory(dbf, comps, {v.N: 1, v.P: 101325, v.T: 1000}, models, parameters=parameters)
    return {"dbf": dbf, "comps": comps, "phases": phases, "models": models, "phase_records": prf}


def _reference(point, system_info, **kwargs):
    "The calculate()-based path (grid disabled)"
    orig = zeq.get_global_min_grid
    zeq.get_global_min_grid = lambda *args: None
    try:
        return zeq._find_global_min_cs(point, system_info, **kwargs)
    finally:
        zeq.get_global_min_grid = orig


def _assert_same_result(res, ref):
    if ref is None:
        assert res is None
        return
    assert res is not None
    cs, dG = res
    ref_cs, ref_dG = ref
    assert float(dG) == float(ref_dG)
    if ref_cs is None:  # tol < 0 and no positive driving force
        assert cs is None
        return
    assert cs.phase_record.phase_name == ref_cs.phase_record.phase_name
    assert float(dG) == float(ref_dG)
    np.testing.assert_array_equal(np.asarray(cs.dof), np.asarray(ref_cs.dof))
    assert cs.NP == ref_cs.NP


def _points(dbf, system_info, conds_list):
    return [point_from_equilibrium(dbf, system_info["comps"], system_info["phases"], conds,
                                   models=system_info["models"], phase_record_factory=system_info["phase_records"])
            for conds in conds_list]


ALCRNI_CONDS = [{v.N: 1, v.P: 101325, v.T: T, v.X('AL'): xal, v.X('CR'): 0.1}
                for T, xal in [(1000, 0.1), (1300, 0.2), (1600, 0.05), (1000, 0.25)]]


@select_database("alcrni.tdb")
def test_global_min_grid_matches_calculate_path(load_database):
    "Fast path == calculate() path: candidate, driving force and site fractions, over conditions and num_candidates"
    dbf = load_database()
    si = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    points = _points(dbf, si, ALCRNI_CONDS)
    for pt in points:
        for num_candidates in (1, 7, 1000, 10**7):
            for tol in (1e-4, -1e6):  # tol < 0: returns the (possibly empty) best candidate
                ref = _reference(pt, si, pdens=60, tol=tol, num_candidates=num_candidates)
                res = zeq._find_global_min_cs(pt, si, pdens=60, tol=tol, num_candidates=num_candidates)
                _assert_same_result(res, ref)
                # repeated call (cached GM)
                res = zeq._find_global_min_cs(pt, si, pdens=60, tol=tol, num_candidates=num_candidates)
                _assert_same_result(res, ref)


@select_database("alcrni.tdb")
def test_global_min_grid_chemical_potentials_shifted(load_database):
    "A point that is not the global minimum (shifted potentials) finds the same new composition set"
    dbf = load_database()
    si = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    pt = _points(dbf, si, ALCRNI_CONDS[:1])[0]
    mu0 = np.array(pt.chemical_potentials)
    found = 0
    for shift in ([3000., 0., 0.], [0., 5000., -2000.], [-500., 800., 0.]):
        pt.chemical_potentials = mu0 + np.array(shift)
        ref = _reference(pt, si, pdens=60, tol=1e-4, num_candidates=1000)
        found += ref is not None
        _assert_same_result(zeq._find_global_min_cs(pt, si, pdens=60, tol=1e-4, num_candidates=1000), ref)
    assert found > 0


def test_global_min_grid_parameters_invalidate_cache():
    "Changing a symbolic parameter in place on the PhaseRecordFactory invalidates the cached GM"
    dbf = Database("""
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    FUNCTION VV0001 1 0; 6000 N !
    PHASE ALPHA % 1 1 !
    CONSTITUENT ALPHA :A,B: !
    PHASE BETA % 1 1 !
    CONSTITUENT BETA :A,B: !
    PARAMETER G(ALPHA,A;0) 1 0; 6000 N !
    PARAMETER G(ALPHA,B;0) 1 0; 6000 N !
    PARAMETER G(BETA,A;0) 1 500; 6000 N !
    PARAMETER G(BETA,B;0) 1 -500; 6000 N !
    PARAMETER L(ALPHA,A,B;0) 1 VV0001; 6000 N !
    """)
    comps, phases = ['A', 'B'], ['ALPHA', 'BETA']
    si = _system_info(dbf, comps, phases, parameters={'VV0001': 0.0})
    pt = point_from_equilibrium(dbf, comps, phases, {v.N: 1, v.P: 101325, v.T: 800, v.X('B'): 0.3},
                                parameters={'VV0001': 0.0})
    results = []
    for val in (0.0, 20000.0, -20000.0, 0.0):
        si["phase_records"].update_parameters({'VV0001': val})
        ref = _reference(pt, si, pdens=200, tol=-1e6, num_candidates=10)
        res = zeq._find_global_min_cs(pt, si, pdens=200, tol=-1e6, num_candidates=10)
        _assert_same_result(res, ref)
        results.append(float(res[1]))
    assert results[0] == results[3]
    assert len(set(results)) > 1
    # The cached GM at the same conditions follows the parameter
    grid = gmc.get_global_min_grid(si, 200)
    sv = np.array([1.0, 101325., 800.])
    gms = []
    for val in (0.0, 20000.0):
        si["phase_records"].update_parameters({'VV0001': val})
        gms.append(grid.evaluate(sv, tuple(sv))[1].copy())
    assert not np.array_equal(gms[0], gms[1])


@select_database("alcrni.tdb")
@pytest.mark.parametrize("n_threads", ["1", "2", "5"])
def test_global_min_grid_threads_bit_identical(load_database, monkeypatch, n_threads):
    "Splitting the GM evaluation over threads gives exactly the serial PhaseRecord.prop_2d values"
    dbf = load_database()
    si = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    monkeypatch.setenv("PYCALPHAD_MAPPING_THREADS", n_threads)
    monkeypatch.setattr(gmc, "_MIN_ROWS_PER_TASK", 64)  # many tasks, including tiny phases
    monkeypatch.setattr(gmc, "_MIN_THREADED_ROWS", 0)
    pools = []
    orig_get_pool = gmc._get_pool
    monkeypatch.setattr(gmc, "_get_pool", lambda n: pools.append(n) or orig_get_pool(n))
    grid = gmc.get_global_min_grid(si, 60)
    for T in (500., 1234.5, 2500.):
        sv = np.array([1.0, 101325., T])
        _, gm = grid.evaluate(sv, tuple(sv))
        for e in grid.entries:
            expected = np.zeros(e.n_pts)
            dof = np.ascontiguousarray(np.concatenate([np.tile(sv, (e.n_pts, 1)), e.pts], axis=1))
            e.pr.prop_2d(expected, dof, b"GM")
            np.testing.assert_array_equal(gm[e.start:e.end], expected)
    assert len(pools) == (0 if n_threads == "1" else 3)


@select_database("alcrni.tdb")
def test_global_min_grid_non_reentrant_backend_falls_back(load_database, monkeypatch):
    "Functions not known to be reentrant are evaluated serially, in the calling thread (same values)"
    dbf = load_database()
    si = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    monkeypatch.setenv("PYCALPHAD_MAPPING_THREADS", "4")
    monkeypatch.setattr(gmc, "_MIN_ROWS_PER_TASK", 64)
    monkeypatch.setattr(gmc, "_MIN_THREADED_ROWS", 0)
    grid = gmc.get_global_min_grid(si, 60)
    sv = np.array([1.0, 101325., 1100.])
    _, threaded = grid.evaluate(sv, tuple(sv))
    grid._gm_cache.clear()
    grid._gm_funcs = None
    monkeypatch.setattr(gmc, "_is_reentrant", lambda f: False)
    def no_pool(n):
        raise AssertionError("non-reentrant functions must not be called from worker threads")
    monkeypatch.setattr(gmc, "_get_pool", no_pool)
    _, serial = grid.evaluate(sv, tuple(sv))
    np.testing.assert_array_equal(threaded, serial)


@select_database("alcrni.tdb")
def test_global_min_grid_keys(load_database):
    "Grids are per (factory, pdens, models); the system_info memo follows replaced entries"
    dbf = load_database()
    si = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    g1 = gmc.get_global_min_grid(si, 60)
    assert gmc.get_global_min_grid(si, 60) is g1
    assert gmc.get_global_min_grid(si, 70) is not g1
    # A different phase list on the same factory
    si["phases"] = ['LIQUID', 'FCC_A1']
    g2 = gmc.get_global_min_grid(si, 60)
    assert {e.phase_name for e in g2.entries} == {'LIQUID', 'FCC_A1'}
    # Another factory (e.g. another Database) never shares a grid
    si2 = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    assert gmc.get_global_min_grid(si2, 60) is not g1
    # Different components
    si3 = _system_info(dbf, ['AL', 'NI', 'VA'], sorted(dbf.phases))
    g3 = gmc.get_global_min_grid(si3, 60)
    assert g3.num_components == 2


@select_database("alcrni.tdb")
def test_global_min_grid_falls_back_on_unsupported_conditions(load_database):
    "N != 1 or missing state variables go through calculate() (which raises as before)"
    dbf = load_database()
    si = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    pt = _points(dbf, si, ALCRNI_CONDS[:1])[0]
    pt.global_conditions[v.N] = 2
    with pytest.raises(Exception):
        zeq._find_global_min_cs(pt, si, pdens=60)


@select_database("alcocrni.tdb")
def test_global_min_grid_released_after_mapping(load_database):
    "Grids are dropped when do_map returns, and nothing keeps the factory alive afterwards"
    dbf = load_database()
    strategy = StepStrategy(dbf, ["CR", "NI", "VA"], ["BCC_A2", "FCC_A1", "LIQUID"],
                            conditions={v.T: (1300, 2000, 50), v.X("CR"): 0.8, v.P: 101325})
    seen = []
    orig = gmc.get_global_min_grid
    def spy(system_info, pdens):
        g = orig(system_info, pdens)
        seen.append(weakref.ref(g))
        return g
    zeq_orig = zeq.get_global_min_grid
    zeq.get_global_min_grid = spy
    try:
        strategy.do_map()
    finally:
        zeq.get_global_min_grid = zeq_orig
    assert len(seen) > 0
    prf = strategy.phase_records
    assert getattr(prf, gmc._GRID_ATTR) == {}
    assert getattr(prf, gmc._SESSIONS_ATTR) == 0
    assert "_global_min_grid_cache" not in strategy.system_info
    gc.collect()
    # No grid (with its GM cache) outlives the mapping, even while the strategy is kept
    assert all(r() is None for r in seen)
    # and no worker threads are left running
    assert gmc._POOL is None


@select_database("alcocrni.tdb")
def test_mapping_session_nesting(load_database):
    dbf = load_database()
    si = _system_info(dbf, ["CR", "NI", "VA"], ["BCC_A2", "FCC_A1", "LIQUID"])
    with gmc.mapping_session(si):
        g = gmc.get_global_min_grid(si, 50)
        with gmc.mapping_session(dict(si)):
            assert gmc.get_global_min_grid(si, 50) is g
        # inner session ended: the outer one still holds the grid
        assert gmc.get_global_min_grid(si, 50) is g
    assert getattr(si["phase_records"], gmc._GRID_ATTR) == {}
    assert gmc.get_global_min_grid(si, 50) is not g


@select_database("alcrni.tdb")
def test_select_candidates_matches_original_selection(load_database):
    "Same candidates as the phase-name based selection in _find_global_min_cs, including ties and NaNs"
    dbf = load_database()
    si = _system_info(dbf, ALCRNI_COMPS, sorted(dbf.phases))
    grid = gmc.get_global_min_grid(si, 20)
    phase_names = np.concatenate([np.full(e.n_pts, e.phase_name) for e in grid.entries])

    def original(dGs, num_candidates):
        num_candidates = np.amin([num_candidates, len(dGs)])
        threshold = np.partition(dGs, -num_candidates)[-num_candidates]
        top_indices = np.flatnonzero(dGs >= threshold)
        sorted_indices = top_indices[np.argsort(dGs[top_indices], kind='stable')[::-1]][:num_candidates]
        sorted_phases = phase_names[sorted_indices]
        return [(str(p), int(sorted_indices[np.argmax(sorted_phases == p)])) for p in np.unique(sorted_phases)]

    rng = np.random.default_rng(0)
    n = grid.n_total
    cases = [rng.normal(size=n),
             np.round(rng.normal(size=n), 1),        # many ties
             np.zeros(n)]                             # all tied
    with_nan = rng.normal(size=n); with_nan[rng.choice(n, 5, replace=False)] = np.nan
    all_nan_top = rng.normal(size=n); all_nan_top[[0, n // 2, n - 1]] = np.nan
    cases += [with_nan, all_nan_top]
    for dGs in cases:
        for k in (1, 2, 3, 10, 1000, n, n + 5):
            got = [(e.phase_name, e.start + i) for e, i, _ in grid.select_candidates(dGs, k)]
            assert got == original(dGs, k)
