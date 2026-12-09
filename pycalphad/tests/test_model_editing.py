"""
Models stay editable in place: an edit takes effect in the Workspace that owns the Model,
and never leaks into other Workspaces or calls, while unedited Workspaces keep sharing
what the per-Database cache built.
"""
import copy
import pickle
import threading
from collections import OrderedDict

import numpy as np
import pytest
from symengine import S

from pycalphad import Database, Model, Workspace, equilibrium, variables as v
from pycalphad.core import cache as db_cache

COMPS = ['AL', 'CR', 'NI', 'VA']
CONDS = {v.T: 1273, v.P: 101325, v.N: 1, v.X('AL'): 0.1, v.X('CR'): 0.1}
SHIFT = -5000.0


@pytest.fixture
def dbf():
    db_cache.db_cache_clear()
    from importlib.resources import files
    import pycalphad.tests.databases as dbs
    yield Database(str(files(dbs) / 'alcrni.tdb'))
    db_cache.db_cache_clear()


def gm(wks):
    return float(np.ravel(wks.get('GM'))[0])


def reference_gm(dbf):
    return gm(Workspace(dbf, COMPS, list(dbf.phases), CONDS))


def test_edit_before_solve_takes_effect(dbf):
    ref = reference_gm(dbf)  # fills the shared caches
    wks = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    wks.models['L12_FCC'].models['custom'] = S(SHIFT)
    assert gm(wks) == pytest.approx(ref + SHIFT)


def test_edit_after_solve_takes_effect(dbf):
    wks = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    ref = gm(wks)
    wks.models['L12_FCC'].models['custom'] = S(SHIFT)
    assert gm(wks) == pytest.approx(ref + SHIFT)
    del wks.models['L12_FCC'].models['custom']
    assert gm(wks) == pytest.approx(ref)


@pytest.mark.parametrize('how', ['setitem', 'update', 'reassign', 'pop', 'setdefault'])
def test_every_kind_of_contribution_edit_takes_effect(dbf, how):
    wks = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    ref = gm(wks)
    mod = wks.models['L12_FCC']
    if how == 'setitem':
        mod.models['custom'] = S(SHIFT)
    elif how == 'update':
        mod.models.update({'custom': S(SHIFT)})
    elif how == 'reassign':
        mod.models = OrderedDict(list(mod.models.items()) + [('custom', S(SHIFT))])
    elif how == 'pop':
        mod.models['custom'] = S(0)
        gm(wks)
        mod.models.pop('custom')
        mod.models['custom'] = S(SHIFT)
    elif how == 'setdefault':
        mod.models.setdefault('custom', S(SHIFT))
    assert gm(wks) == pytest.approx(ref + SHIFT)


def test_edits_do_not_leak_into_other_workspaces(dbf):
    ref = reference_gm(dbf)
    edited = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    edited.models['L12_FCC'].models['custom'] = S(SHIFT)
    assert gm(edited) == pytest.approx(ref + SHIFT)
    fresh = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    assert 'custom' not in fresh.models['L12_FCC'].models
    assert gm(fresh) == ref
    eq = equilibrium(dbf, COMPS, list(dbf.phases), CONDS)
    assert float(eq.GM.values.ravel()[0]) == ref
    # and the edited Workspace keeps its edit
    assert gm(edited) == pytest.approx(ref + SHIFT)


def test_unedited_workspaces_share_the_phase_record_factory(dbf):
    a = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    b = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    assert a.phase_record_factory is b.phase_record_factory
    # but not the Models
    assert a.models['L12_FCC'] is not b.models['L12_FCC']
    b.models['L12_FCC'].models['custom'] = S(SHIFT)
    assert a.phase_record_factory is not b.phase_record_factory
    c = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    assert c.phase_record_factory is a.phase_record_factory


def test_attribute_edit_takes_effect(dbf):
    wks = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    gm(wks)
    for mod in wks.models.values():
        mod.MYPROP = S(42.0) + 0 * v.T
    assert float(np.ravel(wks.get('MYPROP'))[0]) == pytest.approx(42.0)
    for mod in wks.models.values():
        mod.MYPROP = S(7.0) + 0 * v.T
    assert float(np.ravel(wks.get('MYPROP'))[0]) == pytest.approx(7.0)


def test_private_attribute_is_not_an_edit(dbf):
    wks = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    prf = wks.phase_record_factory
    wks.models['L12_FCC']._some_internal_cache = object()
    assert wks.phase_record_factory is prf


def test_user_model_instances_edit_after_solve(dbf):
    "Model instances passed by the user are not cached, but their edits still take effect."
    mods = {name: Model(dbf, COMPS, name) for name in ('LIQUID', 'L12_FCC', 'BCC_A2', 'B2')}
    wks = Workspace(dbf, COMPS, list(mods), CONDS, models=mods)
    ref = gm(wks)
    mods['L12_FCC'].models['custom'] = S(SHIFT)
    assert gm(wks) == pytest.approx(ref + SHIFT)


def test_workspace_copy_sees_edits_of_shared_models(dbf):
    wks = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    ref = gm(wks)
    other = wks.copy()
    assert gm(other) == ref
    wks.models['L12_FCC'].models['custom'] = S(SHIFT)
    assert gm(wks) == pytest.approx(ref + SHIFT)
    assert gm(other) == pytest.approx(ref + SHIFT)


def test_model_pickle_and_copy_keep_tracking(dbf):
    mod = Model(dbf, COMPS, 'L12_FCC')
    for clone in (pickle.loads(pickle.dumps(mod)), copy.copy(mod), copy.deepcopy(mod), mod._private_copy()):
        assert clone == mod
        assert clone.models is not mod.models
        version = clone.__dict__.get('_edit_version', 0)
        clone.models['custom'] = S(SHIFT)
        assert clone._edit_version > version
        assert 'custom' not in mod.models
        assert clone != mod


def test_model_equality_ignores_edit_bookkeeping(dbf):
    a = Model(dbf, COMPS, 'L12_FCC')
    b = Model(dbf, COMPS, 'L12_FCC')
    a.models['x'] = S(1)
    del a.models['x']
    assert a == b


class _SubclassModel(Model):
    "A subclass that sets attributes after Model.__init__ (counts as edits during construction)."
    def __init__(self, dbe, comps, phase_name, parameters=None):
        super().__init__(dbe, comps, phase_name, parameters=parameters)
        self.models['extra'] = S(0)
        self.EXTRA = S(1)


def test_subclass_models_share_while_unedited(dbf):
    a = Workspace(dbf, COMPS, list(dbf.phases), CONDS, models=_SubclassModel)
    b = Workspace(dbf, COMPS, list(dbf.phases), CONDS, models=_SubclassModel)
    assert a.phase_record_factory is b.phase_record_factory
    ref = gm(a)
    b.models['L12_FCC'].models['extra'] = S(SHIFT)
    assert gm(b) == pytest.approx(ref + SHIFT)
    assert gm(a) == ref


def test_edits_in_threads_stay_in_their_workspace(dbf):
    ref = reference_gm(dbf)
    results = {}

    def work(shift):
        wks = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
        wks.models['L12_FCC'].models['custom'] = S(shift)
        results[shift] = gm(wks)

    threads = [threading.Thread(target=work, args=(shift,)) for shift in (-1000.0, -2000.0, -3000.0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for shift, value in results.items():
        assert value == pytest.approx(ref + shift)
    assert gm(Workspace(dbf, COMPS, list(dbf.phases), CONDS)) == ref


def test_unedited_copies_share_cache_keys_edited_ones_do_not(dbf):
    "Caches keyed on Model identity (e.g. sampled site fractions) are shared only by unedited copies."
    a = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    b = Workspace(dbf, COMPS, list(dbf.phases), CONDS)
    ma, mb = a.models['L12_FCC'], b.models['L12_FCC']
    assert ma._sharing_key() is mb._sharing_key()
    assert ma._sharing_key() is not ma
    mb.site_ratios = tuple(mb.site_ratios)  # any public assignment is an edit
    assert mb._sharing_key() is mb
    assert ma._sharing_key() is not mb
