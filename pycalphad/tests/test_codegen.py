"""
Tests for code generation from SymPy/SymEngine objects.
"""

import pickle
from importlib.resources import files
import numpy as np
from symengine.lib.symengine_wrapper import LambdaDouble, LLVMDouble
import pycalphad.tests.databases
from pycalphad import Database, Model, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.codegen.sympydiff_utils import build_functions, build_constraint_functions
from pycalphad.tests.fixtures import select_database, load_database


@select_database("alnipt.tdb")
def test_build_functions_options(load_database):
    """The correct SymEngine backend can be chosen for build_functions"""
    dbf = load_database()
    mod = Model(dbf, ['AL'], 'LIQUID')
    int_cons = mod.get_internal_constraints()

    backend = 'lambda'
    fs_lambda = build_functions(mod.GM, mod.GM.free_symbols,
                                include_obj=True, func_options={'backend': backend},
                                include_grad=True, grad_options={'backend': backend},
                                include_hess=True, hess_options={'backend': backend})
    assert isinstance(fs_lambda.func, LambdaDouble)
    assert isinstance(fs_lambda.grad, LambdaDouble)
    assert isinstance(fs_lambda.hess, LambdaDouble)

    cfs_lambda = build_constraint_functions(mod.GM.free_symbols, int_cons,
                                            func_options={'backend': backend},
                                            jac_options={'backend': backend},
                                            hess_options={'backend': backend})
    assert isinstance(cfs_lambda.cons_func, LambdaDouble)
    assert isinstance(cfs_lambda.cons_jac, LambdaDouble)
    assert isinstance(cfs_lambda.cons_hess, LambdaDouble)

    backend = 'llvm'
    fs_llvm = build_functions(mod.GM, mod.GM.free_symbols,
                              include_obj=True, func_options={'backend': backend},
                              include_grad=True, grad_options={'backend': backend},
                              include_hess=True, hess_options={'backend': backend})
    print(fs_llvm.func)
    print(fs_lambda.func)
    assert isinstance(fs_llvm.func, LLVMDouble)
    assert isinstance(fs_llvm.grad, LLVMDouble)
    assert isinstance(fs_llvm.hess, LLVMDouble)

    cfs_llvm = build_constraint_functions(mod.GM.free_symbols, int_cons,
                                          func_options={'backend': backend},
                                          jac_options={'backend': backend},
                                          hess_options={'backend': backend})
    assert isinstance(cfs_llvm.cons_func, LLVMDouble)
    assert isinstance(cfs_llvm.cons_jac, LLVMDouble)
    assert isinstance(cfs_llvm.cons_hess, LLVMDouble)


@select_database("alnipt.tdb")
def test_phase_records_are_picklable(load_database):
    dbf = load_database()
    dof = np.array([300, 1.0])

    mod = Model(dbf, ['AL'], 'LIQUID')
    prxs = PhaseRecordFactory(dbf, [v.Species('AL')], [v.T], {'LIQUID': mod})
    prx_liquid = prxs['LIQUID']

    out = np.array([0.0])
    prx_liquid.obj(out, dof)

    prx_loaded = pickle.loads(pickle.dumps(prx_liquid))
    out_unpickled = np.array([0.0])
    prx_loaded.obj(out_unpickled, dof)

    assert np.isclose(out_unpickled[0], -1037.653911)
    assert np.all(out == out_unpickled)


@select_database("alnipt.tdb")
def test_phase_record_from_numpy_phase_name(load_database):
    "PhaseRecordFactory accepts phase names from numpy arrays, as the solver passes them from grids."
    dbf = load_database()
    mod = Model(dbf, ['AL'], 'LIQUID')
    prxs = PhaseRecordFactory(dbf, [v.Species('AL')], [v.T], {'LIQUID': mod})
    prx_liquid = prxs[np.array(['LIQUID'])[0]]
    out = np.array([0.0])
    prx_liquid.obj(out, np.array([300, 1.0]))
    assert type(prx_liquid.phase_name) is str
    assert np.isclose(out[0], -1037.653911)


def test_exponents_of_negative_bases_can_be_built():
    """A simple expression that substitues to an exponent of a negative base does not raise an exception."""
    # This is a canary test for the simplest case
    dbf = Database("""
    ELEMENT C GRAPHITE 1.2011E+01  1.0540E+03  5.7400E+00!
    PHASE LIQUID:L %  1  1.0  !
    CONSTITUENT LIQUID:L :C:  !
    FUNCTION X 298.15 -1; 6000 N !
    PARAMETER G(LIQUID,C;0) 298.15 X**(2); 6000 N !
    """)
    mod = Model(dbf, ["C"], "LIQUID")
    mod_vars = [v.N, v.P, v.T] + mod.site_fractions
    int_cons = mod.get_internal_constraints()

    # lambdify uses real=True by default, which raises if the expression contains complex numbers
    # (-1)**(2.0) evaluates to a number with a (small) complex part in SymEngine, even though (-1)**(2) is real.
    # calling our build functions should not raise if this is the case
    build_functions(mod.GM, mod_vars, include_obj=True, include_grad=True, include_hess=True)
    build_constraint_functions(mod_vars, int_cons)


@select_database("cfe_broshe.tdb")
def test_complex_numbers_generated_in_complicated_models_can_be_built(load_database):
    """A real model with deeply nested complex numbers should build without raising."""
    # Solutions to the simplest approach might not be sufficient for a real
    # case, due to bugs and specific behavior in our Model and build implementations.
    # In this case, the base of an exponent expression in GPCL2C evaluates to a constant, negative number.
    dbf = load_database()
    mod = Model(dbf, ["C"], "LIQUID")
    mod_vars = [v.N, v.P, v.T] + mod.site_fractions
    int_cons = mod.get_internal_constraints()

    build_functions(mod.GM, mod_vars, include_obj=True, include_grad=True, include_hess=True)
    build_constraint_functions(mod_vars, int_cons)


@select_database("crtiv_ghosh.tdb")
def test_equal_energies_from_different_databases_compile_identically(load_database):
    "Equal energies written differently by two databases compile to identical functions."
    points = np.array([[1, 101325, T, 1] for T in np.linspace(300, 3000, 100)])
    out = []
    for dbf in (load_database(), Database(files(pycalphad.tests.databases).joinpath("CrFeNb_Jacob2016.tdb"))):
        mod = Model(dbf, ['CR'], 'LIQUID')
        build_functions.cache_clear()
        out.append(build_functions(mod.GM, [v.N, v.P, v.T] + mod.site_fractions).func(points))
    np.testing.assert_array_equal(out[0], out[1])


def _count_lambdify(monkeypatch, disk_cache_off=True):
    "Record the expressions passed to lambdify (by default with the on-disk cache off, as these tests count compiles)."
    import pycalphad.codegen.sympydiff_utils as su
    from pycalphad.codegen import disk_cache
    if disk_cache_off:
        monkeypatch.delenv(disk_cache.ENV_VAR, raising=False)
    calls = []
    real_lambdify = su.lambdify
    def counting_lambdify(*args, **kwargs):
        calls.append(args[1])
        return real_lambdify(*args, **kwargs)
    monkeypatch.setattr(su, 'lambdify', counting_lambdify)
    return calls


@select_database("alcrni.tdb")
def test_build_functions_compiles_each_piece_once(load_database, monkeypatch):
    "Separate requests for the function, gradient and Hessian of one expression compile each piece once."
    dbf = load_database()
    mod = Model(dbf, ['AL', 'CR', 'NI', 'VA'], 'LIQUID')
    variables = [v.N, v.P, v.T] + mod.site_fractions
    build_functions.cache_clear()
    calls = _count_lambdify(monkeypatch)
    only_func = build_functions(mod.GM, variables)
    assert len(calls) == 1 and only_func.grad is None and only_func.hess is None
    with_grad = build_functions(mod.GM, variables, include_grad=True)
    with_hess = build_functions(mod.GM, variables, include_hess=True)
    assert len(calls) == 3
    assert with_grad.func is only_func.func and with_hess.func is only_func.func
    assert with_hess.grad is None
    # the pieces evaluate as a direct build of everything at once does
    build_functions.cache_clear()
    everything = build_functions(mod.GM, variables, include_grad=True, include_hess=True)
    assert len(calls) == 6
    point = np.array([1, 101325, 1300, 0.2, 0.3, 0.5])
    np.testing.assert_array_equal(only_func.func(point), everything.func(point))
    np.testing.assert_array_equal(with_grad.grad(point), everything.grad(point))
    np.testing.assert_array_equal(with_hess.hess(point), everything.hess(point))


def test_constant_outputs_share_compiled_functions(monkeypatch):
    "Functions whose outputs are all numbers are compiled once per (constants, number of inputs, options)."
    from symengine import Symbol, Integer, Float
    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
    build_functions.cache_clear()
    calls = _count_lambdify(monkeypatch)
    lin1 = build_functions(2 * x + 3 * y, [x, y], include_grad=True, include_hess=True)
    lin2 = build_functions(2 * y + 3 * x, [y, x], include_grad=True, include_hess=True)
    # each function and gradient is compiled; the zero Hessian is shared
    assert lin1.hess is lin2.hess
    assert lin1.grad is lin2.grad  # [2, 3] for both
    assert len(calls) == 4
    np.testing.assert_array_equal(lin1.grad([5., 7.]), [2., 3.])
    np.testing.assert_array_equal(lin1.hess([5., 7.]), [[0., 0.], [0., 0.]])
    # other constants, another number of inputs, or other options are not shared
    lin3 = build_functions(3 * x + 2 * y, [x, y], include_grad=True)
    assert lin3.grad is not lin1.grad
    np.testing.assert_array_equal(lin3.grad([5., 7.]), [3., 2.])
    lin4 = build_functions(2 * x + 3 * y + 0 * z, [x, y, z], include_hess=True)
    assert lin4.hess is not lin1.hess
    assert np.asarray(lin4.hess(np.array([1., 2., 3.]))).shape == (3, 3)
    lambda_hess = build_functions(2 * x + 3 * y, [x, y], include_hess=True, hess_options={'backend': 'lambda'}).hess
    assert lambda_hess is not lin1.hess
    # an integer and a float constant are distinct
    f_int = build_functions(2 * x, [x], include_grad=True).grad
    f_float = build_functions(Float(2.0) * x, [x], include_grad=True).grad
    assert f_int is not f_float
    # clearing the cache clears the shared functions too
    n = len(calls)
    build_functions.cache_clear()
    assert build_functions(2 * x + 3 * y, [x, y], include_hess=True).hess is not lin1.hess
    assert len(calls) == n + 2


@select_database("alcrni.tdb")
def test_phase_record_factory_moles_and_caches(load_database, monkeypatch):
    "The factory's moles are Model.moles exactly, and each compiled piece is built once per factory."
    dbf = load_database()
    comps = ['AL', 'CR', 'NI', 'VA']
    models = {ph: Model(dbf, comps, ph) for ph in ('LIQUID', 'L12_FCC', 'B2')}
    prf = PhaseRecordFactory(dbf, comps, [v.N, v.P, v.T], models)
    for ph, mod in models.items():
        for el in ('AL', 'CR', 'NI'):
            for pfu in (True, False):
                expr = prf._moles(ph, el, pfu)
                assert expr == mod.moles(el, per_formula_unit=pfu)
                assert str(expr) == str(mod.moles(el, per_formula_unit=pfu))
    calls = _count_lambdify(monkeypatch)
    prf.get('LIQUID')
    n = len(calls)
    assert n > 0
    # G is compiled on first use: function, gradient and Hessian once each
    prf.get_phase_property('LIQUID', 'G', include_grad=False, include_hess=False)
    prf.get_phase_formula_energy('LIQUID')
    assert len(calls) == n + 3
    # asking again for any piece, or for the record, compiles nothing
    prf.get('LIQUID')
    prf.get_phase_formula_moles_element('LIQUID', 'AL', per_formula_unit=True)
    prf.get_phase_formula_moles_element('LIQUID', 'AL', per_formula_unit=False, include_grad=False, include_hess=False)
    prf.get_phase_formula_energy('LIQUID')
    prf.get_phase_property('LIQUID', 'G', include_grad=True, include_hess=False)
    assert len(calls) == n + 3
    res = prf.get_phase_formula_moles_element('LIQUID', 'AL', per_formula_unit=False, include_grad=False, include_hess=False)
    assert res.grad is None and res.hess is None
    # a pickled factory drops its caches and builds again
    loaded = pickle.loads(pickle.dumps(prf))
    assert not any(k in loaded.__dict__ for k in PhaseRecordFactory._CACHES)
    point = np.array([1, 101325, 1500, 0.2, 0.3, 0.5])
    out1, out2 = np.zeros(1), np.zeros(1)
    prf.get('LIQUID').obj(out1, point)
    loaded.get('LIQUID').obj(out2, point)
    np.testing.assert_array_equal(out1, out2)


@select_database("alcrni.tdb")
def test_disk_cache_round_trip(load_database, monkeypatch, tmp_path):
    "With PYCALPHAD_CODEGEN_CACHE_DIR set, compiled functions are stored, loaded back unchanged, and keyed exactly."
    from pycalphad.codegen import disk_cache
    dbf = load_database()
    comps = ['AL', 'CR', 'NI', 'VA']
    mod = Model(dbf, comps, 'LIQUID')
    point = np.array([1, 101325, 1500, 0.2, 0.3, 0.5])

    def evaluate(prf):
        out = []
        for name in ('obj', 'formulaobj'):
            o = np.zeros(1)
            getattr(prf.get('LIQUID'), name)(o, point)
            out.append(o)
        g = np.zeros(6)
        prf.get('LIQUID').formulagrad(g, point)
        h = np.zeros((6, 6))
        prf.get('LIQUID').formulahess(h, point)
        c = np.zeros((1, 6))
        prf.get('LIQUID').internal_cons_jac(c, point)
        return out + [g, h, c]

    # off by default: nothing is written
    monkeypatch.delenv(disk_cache.ENV_VAR, raising=False)
    build_functions.cache_clear()
    reference = evaluate(PhaseRecordFactory(dbf, comps, [v.N, v.P, v.T], {'LIQUID': mod}))
    assert not any(tmp_path.iterdir())

    monkeypatch.setenv(disk_cache.ENV_VAR, str(tmp_path))
    build_functions.cache_clear()
    calls = _count_lambdify(monkeypatch, disk_cache_off=False)
    first = evaluate(PhaseRecordFactory(dbf, comps, [v.N, v.P, v.T], {'LIQUID': mod}))
    n_compiled = len(calls)
    entries = sorted(tmp_path.glob('*/*.pkl'))
    assert n_compiled > 0 and len(entries) > 0
    # a new process (here: cleared in-memory caches and a new factory) loads everything instead of compiling
    build_functions.cache_clear()
    second = evaluate(PhaseRecordFactory(dbf, comps, [v.N, v.P, v.T], {'LIQUID': mod}))
    assert len(calls) == n_compiled
    for a, b, c in zip(reference, first, second):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)
    # a damaged entry is compiled again and replaced
    for entry in entries:
        entry.write_bytes(b'not a pickle')
    build_functions.cache_clear()
    third = evaluate(PhaseRecordFactory(dbf, comps, [v.N, v.P, v.T], {'LIQUID': mod}))
    assert len(calls) > n_compiled
    for a, c in zip(reference, third):
        np.testing.assert_array_equal(a, c)
    assert all(entry.read_bytes() != b'not a pickle' for entry in entries)
    # the lambda backend is never stored
    n_entries = len(list(tmp_path.glob('*/*.pkl')))
    from symengine import Symbol
    build_functions(Symbol('x') ** 3, [Symbol('x')], func_options={'backend': 'lambda'})
    assert len(list(tmp_path.glob('*/*.pkl'))) == n_entries


def test_disk_cache_keys_are_exact():
    "Cache keys tell apart expressions that differ in a number's type or last bit, in symbols, or in input order."
    from symengine import Symbol, Integer, Float, Rational, log
    from pycalphad.codegen.disk_cache import expr_digest, key
    x, y = Symbol('x'), Symbol('y')
    one_ulp = np.nextafter(1.5, 2.0)
    digests = [expr_digest([e]) for e in (x * 3, x * Float(3.0), x * Float(1.5), x * Float(one_ulp), x * Rational(3, 2),
                                          y * 3, x * 3 + log(x), x * 3 + log(y))]
    assert len(set(digests)) == len(digests)
    # keys are taken of canonical graphs, whose form does not depend on how the expression was built
    from pycalphad.codegen.sympydiff_utils import _canonical_real_graph
    built_one_way = sum([x * 3, y, log(x), x * y], Integer(0))
    built_other_way = sum([x * y, log(x), y, 3 * x], Integer(0))
    assert expr_digest([_canonical_real_graph(built_one_way)]) == expr_digest([_canonical_real_graph(built_other_way)])
    d = expr_digest([x * y])
    opts = (('backend', 'llvm'), ('cse', True), ('opt_level', 0))
    assert key('func', (x, y), None, d, opts) != key('func', (y, x), None, d, opts)
    assert key('grad', (x, y), (x, y), d, opts) != key('grad', (x, y), (y, x), d, opts)
    assert key('grad', (x, y), (x, y), d, opts) != key('hess', (x, y), (x, y), d, opts)
    assert key('func', (x, y), None, d, opts) != key('func', (x, y), None, d, opts[:2] + (('opt_level', 1),))
