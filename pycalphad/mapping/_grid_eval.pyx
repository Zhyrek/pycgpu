# distutils: language = c++
"""Evaluate a phase's compiled GM over rows of a dof array without holding the GIL.

Used by the mapping global-minimum grid to split one large evaluation over worker
threads. Each row is computed by the same FastFunction call that
``PhaseRecord.prop_2d`` makes for it, so the values do not depend on how the rows
are split.
"""
cimport cython
from libcpp.string cimport string
from pycalphad.core.phase_rec cimport FastFunction, PhaseRecord


def gm_function(PhaseRecord pr):
    """The FastFunction that ``pr.prop_2d(out, dof, b'GM')`` calls, or None when the
    PhaseRecord has parameters (prop_2d then appends them to every row).
    Must be called with the GIL held (it may compile the function on first use)."""
    cdef string name = b'GM'
    cdef void* ptr
    if pr.parameters.shape[0] != 0:
        return None
    ptr = pr.function_factory.get_func(name)
    return <FastFunction>ptr


@cython.boundscheck(False)
@cython.wraparound(False)
def eval_rows(FastFunction func, double[::1] out, double[:, ::1] dof, Py_ssize_t start, Py_ssize_t stop):
    """out[i] = func(dof[i]) for start <= i < stop, with the GIL released.

    ``dof`` must have exactly the columns the function reads (state variables
    followed by site fractions), as PhaseRecord.prop_2d assumes without parameters.
    """
    cdef Py_ssize_t i
    if start < 0 or start > stop or stop > dof.shape[0] or stop > out.shape[0]:
        raise IndexError('row range out of bounds')
    with nogil:
        for i in range(start, stop):
            func.call(&out[i], &dof[i, 0])
