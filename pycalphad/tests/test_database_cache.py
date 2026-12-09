"""
Tests for the per-Database cache of Models, PhaseRecordFactory objects and grids
(pycalphad.core.cache.db_cache_*).
"""
import copy
import threading
from importlib.resources import files

import numpy as np
import pytest
from symengine import Symbol
from tinydb import where

import pycalphad.core.cache as cache
import pycalphad.tests.databases
from pycalphad import Database, Model, Workspace, equilibrium, variables as v

ALFE_COMPS = ['AL', 'FE', 'VA']
ALFE_CONDS = {v.T: 1300, v.P: 101325, v.N: 1, v.X('AL'): 0.3}


def _fresh_alfe():
    # Not the session-scoped fixture: these tests mutate their Database
    return Database(str(files(pycalphad.tests.databases).joinpath('alfe.tdb')))


def _uncached(fn):
    old = cache.DATABASE_CACHE_ENABLED
    cache.DATABASE_CACHE_ENABLED = False
    try:
        return fn()
    finally:
        cache.DATABASE_CACHE_ENABLED = old


def _eq_values(dbf, comps=ALFE_COMPS, phases=None, conds=ALFE_CONDS, **kwargs):
    phases = list(dbf.phases) if phases is None else phases
    res = equilibrium(dbf, comps, phases, conds, to_xarray=False, **kwargs)
    return {k: np.array(res.data_vars[k][1]) for k in ('GM', 'MU', 'NP', 'X', 'Y', 'Phase')}


def _assert_same(a, b):
    for k in a:
        if a[k].dtype.kind in 'US':
            assert np.array_equal(a[k], b[k]), k
        else:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def _check_mutation(mutate, changes_gm=True, **kwargs):
    "Warm the cache, mutate the Database, and check the next result equals an uncached one"
    dbf = _fresh_alfe()
    before = _eq_values(dbf, **kwargs)
    _eq_values(dbf, **kwargs)  # cache hit
    mutate(dbf)
    after = _eq_values(dbf, **kwargs)
    expected = _uncached(lambda: _eq_values(dbf, **kwargs))
    _assert_same(after, expected)
    if changes_gm:
        assert not np.array_equal(before['GM'], after['GM'])
    return dbf


def test_cache_invalidated_by_add_parameter():
    def mutate(dbf):
        dbf.add_parameter('G', 'FCC_A1', [['AL', 'FE'], ['VA']], 0, -20000.0)
    _check_mutation(mutate)


def test_cache_invalidated_by_tinydb_update():
    def mutate(dbf):
        query = (where('phase_name') == 'LIQUID') & (where('parameter_order') == 1)
        assert len(dbf.search(query)) > 0
        dbf._parameters.update({'parameter': -100000.0}, query)
    _check_mutation(mutate, conds={v.T: 1900, v.P: 101325, v.N: 1, v.X('AL'): 0.3})


def test_cache_invalidated_by_symbol_change():
    def mutate(dbf):
        dbf.symbols['GHSERAL'] = dbf.symbols['GHSERAL'] + 5000
    _check_mutation(mutate)


def test_cache_invalidated_by_model_hints_change():
    def mutate(dbf):
        hints = dbf.phases['BCC_A2'].model_hints
        assert 'ihj_magnetic_afm_factor' in hints
        hints['ihj_magnetic_structure_factor'] = 0.28
    _check_mutation(mutate, conds={v.T: 1000, v.P: 101325, v.N: 1, v.X('AL'): 0.05})


def test_cache_invalidated_by_removing_phase():
    def mutate(dbf):
        del dbf.phases['FCC_A1']
    dbf = _check_mutation(mutate, changes_gm=False, phases=['FCC_A1', 'LIQUID'],
                          conds={v.T: 1000, v.P: 101325, v.N: 1, v.X('AL'): 0.05})
    assert 'FCC_A1' not in Workspace(dbf, ALFE_COMPS, ['FCC_A1', 'LIQUID'], ALFE_CONDS).phases


def test_cache_invalidated_by_refstate_mass_change():
    dbf = _fresh_alfe()
    wks = Workspace(dbf, ALFE_COMPS, list(dbf.phases), ALFE_CONDS)
    before = wks.get('W(AL)')
    dbf.refstates['AL'] = dict(dbf.refstates['AL'], mass=2 * dbf.refstates['AL']['mass'])
    after = Workspace(dbf, ALFE_COMPS, list(dbf.phases), ALFE_CONDS).get('W(AL)')
    expected = _uncached(lambda: Workspace(dbf, ALFE_COMPS, list(dbf.phases), ALFE_CONDS).get('W(AL)'))
    assert after == expected
    assert after != before


def test_cache_distinguishes_components_phases_and_models():
    dbf = _fresh_alfe()

    class NoIdealMixingModel(Model):
        contributions = [c for c in Model.contributions if c[0] != 'idmix']

    cases = [dict(),
             dict(comps=['FE', 'VA'], conds={v.T: 1300, v.P: 101325, v.N: 1}),
             dict(phases=['LIQUID', 'FCC_A1']),
             dict(phases=['LIQUID']),
             dict(model=NoIdealMixingModel),
             dict(model={'LIQUID': NoIdealMixingModel}),
             dict(parameters={'VV0001': 1000.0}) if 'VV0001' in dbf.symbols else dict(calc_opts={'pdens': 10}),
             dict(calc_opts={'pdens': 10}),
             dict(conds={v.T: 1100, v.P: 101325, v.N: 1, v.X('AL'): 0.3})]
    # Interleave the cases twice, so that every one runs both on a cold and on a warm cache
    for kwargs in cases + cases:
        cached = _eq_values(dbf, **kwargs)
        expected = _uncached(lambda: _eq_values(dbf, **kwargs))
        _assert_same(cached, expected)


def test_cache_with_parameters():
    "Workspaces with parameters must not share (or pollute) cached PhaseRecordFactory objects"
    dbf = _fresh_alfe()
    dbf.symbols['VV9999'] = Symbol('VV9999')
    dbf.add_parameter('L', 'LIQUID', [['AL', 'FE']], 0, Symbol('VV9999'))
    conds = {v.T: 1700, v.P: 101325, v.N: 1, v.X('AL'): 0.3}
    gm = {}
    for val in (0.0, -50000.0, 0.0):
        gm.setdefault(val, []).append(_eq_values(dbf, conds=conds, parameters={'VV9999': val})['GM'])
        expected = _uncached(lambda: _eq_values(dbf, conds=conds, parameters={'VV9999': val}))['GM']
        np.testing.assert_array_equal(gm[val][-1], expected)
    assert not np.array_equal(gm[0.0][0], gm[-50000.0][0])
    np.testing.assert_array_equal(gm[0.0][0], gm[0.0][1])


def test_cache_repeated_calls_identical():
    dbf = _fresh_alfe()
    first = _uncached(lambda: _eq_values(dbf))
    for _ in range(3):
        _assert_same(_eq_values(dbf), first)


def test_cache_thread_safety():
    dbf = _fresh_alfe()
    temperatures = [900, 1000, 1100, 1200, 1300, 1400, 1500, 1600]
    expected = {T: _uncached(lambda: _eq_values(dbf, conds={**ALFE_CONDS, v.T: T})) for T in temperatures}
    results = {}
    prfs = {}
    errors = []
    barrier = threading.Barrier(4)

    def worker(idx):
        try:
            barrier.wait()
            for T in temperatures[idx::4] * 3:
                results.setdefault(T, []).append(_eq_values(dbf, conds={**ALFE_CONDS, v.T: T}))
            wks = Workspace(dbf, ALFE_COMPS, list(dbf.phases), ALFE_CONDS)
            prfs[idx] = wks.phase_record_factory
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for T in temperatures:
        for res in results[T]:
            _assert_same(res, expected[T])
    # PhaseRecordFactory objects build their PhaseRecords lazily; each thread gets its own
    assert len({id(prf) for prf in prfs.values()}) == 4


def test_cache_bounded_number_of_databases():
    cache.db_cache_clear()
    dbfs = [_fresh_alfe() for _ in range(cache._MAX_DATABASES + 2)]
    for dbf in dbfs:
        Workspace(dbf, ALFE_COMPS, ['LIQUID'], ALFE_CONDS).eq
    assert len(cache._DB_CACHE) <= cache._MAX_DATABASES
    cache.db_cache_clear()
    assert len(cache._DB_CACHE) == 0


def test_cache_equal_databases_not_shared():
    "Equal-content Databases are distinct cache entries (the cache keys on identity)"
    dbf1 = _fresh_alfe()
    dbf2 = copy.deepcopy(dbf1)
    assert dbf1 == dbf2
    wks1 = Workspace(dbf1, ALFE_COMPS, ['LIQUID'], ALFE_CONDS)
    wks2 = Workspace(dbf2, ALFE_COMPS, ['LIQUID'], ALFE_CONDS)
    assert wks1.models['LIQUID']._dbe is dbf1
    assert wks2.models['LIQUID']._dbe is dbf2
