"""
Workspace.get and equilibrium(output=...) compute common properties for all points at
once (pycalphad.core.workspace_properties); check them against the per-point algorithm.
"""
from collections import OrderedDict
from importlib.resources import files

import numpy as np
import pytest

import pycalphad.tests.databases
from pycalphad import Database, Workspace, equilibrium, as_property, variables as v
from pycalphad.property_framework.units import to_display_units

ALFE_COMPS = ['AL', 'FE', 'VA']
ALFE_CONDS = {v.T: 1300, v.P: 101325, v.N: 1, v.X('AL'): 0.3}


def _fresh_alfe():
    return Database(str(files(pycalphad.tests.databases).joinpath('alfe.tdb')))


def _per_point_get(wks, *props):
    "The Workspace.get algorithm before vectorization, for comparison"
    args = list(map(as_property, props))
    wks._expand_property_arguments(args)
    eq = wks.eq
    arr_size = eq.GM.size
    results = {}
    str_conds_keys = [str(k) for k in eq.coords.keys() if k not in ('vertex', 'component', 'internal_dof')]
    conds_keys = [None] * len(str_conds_keys)
    for k in wks.conditions.keys():
        conds_keys[str_conds_keys.index(str(k))] = k
    for local_index, (index, compsets) in enumerate(wks.enumerate_composition_sets()):
        cur_conds = OrderedDict(zip(conds_keys, [np.asarray(eq.coords[b][a], dtype=np.float64)
                                                 for a, b in zip(index, str_conds_keys)]))
        for arg in args:
            if results.get(arg, None) is None:
                results[arg] = np.zeros((arr_size,) + arg.shape)
            values = arg.compute_property(compsets, cur_conds, eq.MU[index])
            results[arg][local_index, ...] = to_display_units(values, compsets, arg)
    return results


@pytest.mark.filterwarnings('ignore:.*partitioned model:UserWarning')
@pytest.mark.parametrize('dbname,comps,conds', [
    ('alfe.tdb', ['AL', 'FE', 'VA'], {v.T: (600, 1900, 150), v.P: 101325, v.N: 1, v.X('AL'): (0.02, 1, 0.07)}),
    ('alcrni.tdb', ['AL', 'CR', 'NI', 'VA'], {v.T: (1000, 1601, 300), v.P: 101325, v.N: 1,
                                             v.X('AL'): (0.02, 0.3, 0.07), v.X('CR'): (0.02, 0.3, 0.07)}),
])
def test_vectorized_properties_match_per_point(dbname, comps, conds):
    dbf = Database(str(files(pycalphad.tests.databases).joinpath(dbname)))
    other = comps[1]
    wks = Workspace(dbf, comps, list(dbf.phases), conds)
    props = ['GM', 'HM', 'SM', 'CPM', 'HM_MIX', 'degree_of_ordering', 'GM(*)', 'HM(*)', 'NP(*)',
             'X(AL)', f'X({other})', 'X(*,AL)', 'W(AL)', 'W(*,AL)', 'MU(AL)', f'MU({other})', 'T', 'P', 'N',
             'HM.T', 'MU(AL).X(AL)',
             as_property('GM')['kJ/mol'], v.T['degC'], v.X('AL')['%'], as_property('HM')['J/g'],
             as_property('HM.T')['kJ/mol/K'], v.W('AL')['ppm'], v.NP('*')['%']]
    props += [v.Y(phase, 0, 'AL') for phase in ['BCC_A2', 'FCC_A1', 'LIQUID'] if phase in wks.phases]
    props += [v.NP(f'{wks.phases[0]}#2'), v.X(f'{wks.phases[0]}#2', 'AL')]
    vectorized = wks.get_dict(*props)
    reference = _per_point_get(wks, *props)
    assert list(map(str, vectorized.keys())) == list(map(str, reference.keys()))
    for key in reference:
        np.testing.assert_array_equal(vectorized[key].reshape(-1), reference[key].reshape(-1), err_msg=str(key))


def test_vectorized_equal_properties_last_units_win():
    "v.T['degC'] == v.T['degF']; the per-point path keeps the last one's values"
    dbf = _fresh_alfe()
    wks = Workspace(dbf, ALFE_COMPS, list(dbf.phases), {**ALFE_CONDS, v.T: [1000, 1300]})
    res = wks.get_dict(v.T['degC'], v.T['degF'])
    assert len(res) == 1
    np.testing.assert_allclose(list(res.values())[0], (np.array([1000, 1300]) - 273.15) * 9 / 5 + 32)


def test_equilibrium_output_vectorized():
    dbf = _fresh_alfe()
    conds = {v.T: (900, 1600, 200), v.P: 101325, v.N: 1, v.X('AL'): (0.1, 0.6, 0.2)}
    res = equilibrium(dbf, ALFE_COMPS, list(dbf.phases), conds, output=['HM', 'degree_of_ordering'], to_xarray=False)
    wks = Workspace(dbf, ALFE_COMPS, list(dbf.phases), conds)
    reference = _per_point_get(wks, 'HM', 'degree_of_ordering')
    for name, key in zip(['HM', 'degree_of_ordering'], reference):
        np.testing.assert_array_equal(np.asarray(res.data_vars[name][1]).reshape(-1), reference[key])
