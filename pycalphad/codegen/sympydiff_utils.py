"""
This module defines functions for compiling symbolic SymEngine
expressions into fast callable functions.

The SymEngine ``lambdify`` function is used to compile the functions using a
particular backend, with or without common subexpression elimination (CSE).

By default, the LLVM backend is used with the ``opt_level=0`` option and common
subexpression elimination is on, as defined by the module constants::

    LAMBDIFY_DEFAULT_BACKEND = 'llvm'
    LAMBDIFY_DEFAULT_CSE = True
    LAMBDIFY_DEFAULT_LLVM_OPT_LEVEL = 0

Note that as of February 2020, SymEngine only supports using ``'lambda'`` or
``'llvm'`` backends. The LLVM backend uses the LLVM compiler to compile the
expressions, and is slower to build the callable functions than the Lambda
backend, though in principle the LLVM runtime performance can be better as
LLVM can optimize the functions.

Callables produced with the Lambda backend cannot be pickled, since SymEngine
does not define how its objects should be serialized. This is important to
packages that may want to parallelize pycalphad calls and pickle the callable
functions or PhaseRecords. The following issues track this behavior:

* SymEngine: https://github.com/symengine/symengine/issues/1394
* SymEngine.py: https://github.com/symengine/symengine.py/issues/294

"""
from pycalphad.core.cache import cacheit, lru_cache
from pycalphad.core.utils import wrap_symbol
from pycalphad.codegen import disk_cache
from symengine import Add, Basic, ComplexDouble, Piecewise, sympify, lambdify, I, zoo, oo, have_llvm
from collections import namedtuple
from threading import Lock

BuildFunctionsResult = namedtuple('BuildFunctionsResult', ['func', 'grad', 'hess'])
ConstraintFunctions = namedtuple('ConstraintFunctions', ['cons_func', 'cons_jac', 'cons_hess'])

if have_llvm:
    LAMBDIFY_DEFAULT_BACKEND = 'llvm'
else:
    LAMBDIFY_DEFAULT_BACKEND = 'lambda'
LAMBDIFY_DEFAULT_CSE = True
LAMBDIFY_DEFAULT_LLVM_OPT_LEVEL = 0


def _get_lambidfy_options(user_options):
    user_options = user_options if user_options is not None else {}
    user_options.setdefault('cse', LAMBDIFY_DEFAULT_CSE)
    user_options.setdefault('backend', LAMBDIFY_DEFAULT_BACKEND)
    if user_options['backend'] == 'llvm':
        user_options.setdefault('opt_level', LAMBDIFY_DEFAULT_LLVM_OPT_LEVEL)
    return user_options


def _hessian(grad_graphs, wrt):
    "Symmetric Hessian from the gradient, differentiating only the upper triangle."
    hess = [[None] * len(wrt) for _ in wrt]
    for i, g in enumerate(grad_graphs):
        for j in range(i, len(wrt)):
            hess[i][j] = hess[j][i] = g.diff(wrt[j]).xreplace({zoo: oo})
    return hess


def _canonical_real_graph(expr):
    """Copy of expr to compile converted to real numbers in a canonical order.

    Addition terms that are mathematically identical can vary across expressions
    depending on build order and should be canonicalized.
    """
    rebuilt = {}

    def rebuild(e):
        if isinstance(e, type(zoo)):
            return oo
        args = e.args
        if not args:
            # Integer exponents written as doubles can leave negligible imaginary parts (1e-16j)
            return e.xreplace({I: 0.0}) if isinstance(e, ComplexDouble) else e
        out = rebuilt.get(e)
        if out is None:
            args = [rebuild(a) for a in args]
            if isinstance(e, Add):
                # SymEngine's hash is stable across processes (pycalphad's is not),
                # but it has ties that we break by sorting in str form that we
                # don't want to do by default because it is slow.
                if len({Basic.__hash__(a) for a in args}) < len(args):
                    args.sort(key=str)
                args.sort(key=Basic.__hash__)
            elif isinstance(e, Piecewise):
                args = zip(args[::2], args[1::2])
            out = rebuilt[e] = type(e)(*args)
        return out

    return rebuild(sympify(expr))


def _lambdify_options_key(options):
    "The lambdify keyword arguments for user options, and a hashable key for them."
    options = _get_lambidfy_options(dict(options) if options is not None else None)
    return options, tuple(sorted(options.items(), key=lambda kv: kv[0]))


# Compiled functions whose outputs are all numbers (e.g. the gradient of a linear function, or a
# zero Hessian) do not depend on their inputs, so one compiled function serves every request with
# the same constants, number of inputs and lambdify options.
_constant_functions = {}
_constant_functions_lock = Lock()


def _constant_key(exprs):
    "Hashable exact form of a (nested) list of expressions if they are all numbers, else None."
    out = []
    for e in exprs:
        if isinstance(e, (list, tuple)):
            k = _constant_key(e)
        else:
            k = (type(e).__name__, e) if e.is_Number else None
        if k is None:
            return None
        out.append(k)
    return tuple(out)


def _compile(inp, exprs, options):
    "lambdify(inp, exprs, **options), sharing compiled functions whose outputs are all numbers."
    options, options_key = _lambdify_options_key(options)
    constants = _constant_key(exprs)
    if constants is not None:
        key = (len(inp), constants, options_key)
        with _constant_functions_lock:
            func = _constant_functions.get(key)
            if func is None:
                func = _constant_functions[key] = lambdify(inp, exprs, **options)
        return func
    return lambdify(inp, exprs, **options)


class _GraphFunctions:
    """The function, gradient and Hessian of one expression, each compiled the first time it is requested.

    Requests for only the function, only the gradient, etc., of the same expression share one compile
    of each piece. Every piece is compiled from the same canonical graph exactly as before. The
    symbolic graphs are dropped once all three pieces are compiled with the default options.
    """
    _DEFAULT = _lambdify_options_key(None)[1]

    def __init__(self, symengine_graph, inp, wrt):
        self.inp = inp
        self.wrt = wrt
        self._source = symengine_graph
        self._graph = None
        self._grad_graphs = None
        self._digest = None
        self._compiled = {}
        self._lock = Lock()

    def _canonical(self):
        if self._graph is None:
            self._graph = _canonical_real_graph(self._source)
        return self._graph

    def _source_digest(self):
        if self._digest is None:
            self._digest = disk_cache.expr_digest([self._canonical()])
        return self._digest

    def _exprs(self, kind):
        self._canonical()
        if kind == 'func':
            return [self._graph]
        if self._grad_graphs is None:
            self._grad_graphs = [self._graph.diff(w).xreplace({zoo: oo}) for w in self.wrt]
        if kind == 'grad':
            return self._grad_graphs
        if kind == 'hess':
            return _hessian(self._grad_graphs, self.wrt)
        raise ValueError(kind)

    def get(self, kind, options=None):
        "Compiled 'func', 'grad' or 'hess', built with the given lambdify options."
        full_options, options_key = _lambdify_options_key(options)
        key = (kind, options_key)
        with self._lock:
            out = self._compiled.get(key)
            if out is None:
                out = self._compiled[key] = disk_cache.cached_compile(
                    kind, self.inp, None if kind == 'func' else self.wrt, self._source_digest,
                    full_options, options_key, lambda: _compile(self.inp, self._exprs(kind), options))
                if all((k, self._DEFAULT) in self._compiled for k in ('func', 'grad', 'hess')):
                    self._graph = self._grad_graphs = None
        return out


@lru_cache(maxsize=512)
def _graph_functions(symengine_graph, inp, wrt):
    return _GraphFunctions(symengine_graph, inp, wrt)


def _graph_functions_for(symengine_graph, variables, parameters=None, wrt=None):
    "_GraphFunctions for build_functions' arguments: inputs are variables + parameters, wrt defaults to variables."
    if wrt is None:
        wrt = sympify(tuple(variables))
    parameters = () if parameters is None else tuple(wrap_symbol(p) for p in parameters)
    inp = sympify(tuple(variables) + parameters)
    return _graph_functions(symengine_graph, tuple(inp), tuple(wrt))


@lru_cache(maxsize=512)
def build_functions(symengine_graph, variables, parameters=None, wrt=None,
                    include_obj=True, include_grad=False, include_hess=False,
                    func_options=None, grad_options=None, hess_options=None):
    r"""Build function, gradient, and Hessian callables of the symengine_graph.

    Parameters
    ----------
    symengine_graph : symengine.Basic
        symengine expression to compile,
        :math:`f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}`,
        which will corresponds to ``symengine_graph(variables+parameters)``
    variables : List[symengine.Symbol]
        Free variables in the symengine_graph. By convention these are usually all
        instances of StateVariables.
    parameters : Optional[List[symengine.Symbol]]
        Free variables in the symengine_graph. These are typically external
        parameters that are controlled by the user.
    wrt : Optional[List[symengine.Symbol]]
        Variables to differentiate *with respect to* for the gradient and
        Hessian callables. If None, will fall back to ``variables``.
    include_obj : Optional[bool]
        Whether to build the symengine_graph callable,
        :math:`f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}`
    include_grad : Optional[bool]
        Whether to build the gradient callable,
        :math:`\\pmb{g}(x) = \\nabla f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}^{n}`
    include_hess : Optional[bool]
        Whether to build the Hessian callable,
        :math:`\mathbb{H}(x) = \\nabla^2 f(x) : \mathbb{R}^{n} \\rightarrow \mathbb{R}^{n \\times n}`
    func_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling the function.
    grad_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling the gradient.
    hess_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling Hessian.

    Returns
    -------
    BuildFunctionsResult

    Notes
    -----
    Default options for compiling the function, gradient and Hessian are defined by ``_get_lambdify_options``.

    """
    func, grad, hess = None, None, None
    # Complex infinity (zoo) is replaced by real infinity and complex numbers by their real
    # parts in the function and its derivatives, because SymEngine cannot lambdify complex numbers.
    graph_functions = _graph_functions_for(symengine_graph, variables, parameters, wrt)
    func = graph_functions.get('func', func_options)
    if include_grad:
        grad = graph_functions.get('grad', grad_options)
    if include_hess:
        hess = graph_functions.get('hess', hess_options)
    return BuildFunctionsResult(func=func, grad=grad, hess=hess)


def _clear_build_functions_caches(_clear_outer=build_functions.cache_clear):
    "Clear build_functions' cache and the shared compiled pieces behind it."
    _clear_outer()
    _graph_functions.cache_clear()
    with _constant_functions_lock:
        _constant_functions.clear()


build_functions.cache_clear = _clear_build_functions_caches


@cacheit
def build_constraint_functions(variables, constraints, parameters=None, func_options=None, jac_options=None, hess_options=None):
    """Build callables functions for the constraints, constraint Jacobian, and constraint Hessian.

    Parameters
    ----------
    variables : List[symengine.Symbol]
        Free variables in the symengine_graph. By convention these are usually all
        instances of StateVariables.
    constraints : List[symengine.Basic]
        List of SymEngine expression to compile
    parameters : Optional[List[symengine.Symbol]]
        Free variables in the symengine_graph. These are typically external
        parameters that are controlled by the user.
    func_options : None, optional
        Options to pass to ``lambdify`` when compiling the function.
    jac_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling the Jacobian.
    hess_options : Optional[Dict[str, str]]
        Options to pass to ``lambdify`` when compiling Hessian.

    Returns
    -------
    ConstraintFunctions

    Notes
    -----
    Default options for compiling the function, gradient and Hessian are defined by ``_get_lambdify_options``.

    """
    if parameters is None:
        parameters = []
    else:
        parameters = [wrap_symbol(p) for p in parameters]
    variables = tuple(variables)
    wrt = variables
    parameters = tuple(parameters)
    constraint_func, jacobian_func, hessian_func = None, None, None
    # Replace complex infinity (zoo) with real infinity because SymEngine
    # cannot lambdify complex numbers. We also replace in the derivatives in
    # case some differentiation would produce a complex infinity. The
    # replacement is assumed to be cheap enough that it's safer to replace the
    # complex values and pay the minor time penalty.
    inp = sympify(variables + parameters)
    graph = sympify([_canonical_real_graph(f) for f in constraints])
    digest = []
    def source_digest():
        if not digest:
            digest.append(disk_cache.expr_digest([graph]))
        return digest[0]
    def cached(kind, kind_wrt, options, compile_func):
        full_options, options_key = _lambdify_options_key(options)
        return disk_cache.cached_compile(kind, inp, kind_wrt, source_digest, full_options, options_key, compile_func)
    grad_graphs = []
    def get_grad_graphs():
        if not grad_graphs:
            grad_graphs.extend(list(c.diff(w).xreplace({zoo: oo}) for w in wrt) for c in graph)
        return grad_graphs

    constraint_func = cached('cons_func', None, func_options,
                             lambda: lambdify(inp, [graph], **_get_lambidfy_options(func_options)))
    jacobian_func = cached('cons_jac', wrt, jac_options,
                           lambda: _compile(inp, get_grad_graphs(), jac_options))
    hessian_func = cached('cons_hess', wrt, hess_options,
                          lambda: _compile(inp, [_hessian(c, wrt) for c in get_grad_graphs()], hess_options))
    return ConstraintFunctions(cons_func=constraint_func, cons_jac=jacobian_func, cons_hess=hessian_func)
