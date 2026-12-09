# distutils: language = c++
"""Evaluate a phase's compiled GM over sampled points without holding the GIL.

Used by the mapping global-minimum grid to split one large evaluation over worker
threads. Each point is computed by the same FastFunction call, on the same input
row (state variables followed by site fractions), that ``PhaseRecord.prop_2d``
makes for it, so the values do not depend on how the points are split.
"""
cimport cython
from libc.stdlib cimport malloc, free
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
def eval_rows(FastFunction func, double[::1] out, const double[::1] statevars,
              const double[:, ::1] points, Py_ssize_t start, Py_ssize_t stop):
    """out[i] = func([*statevars, *points[i]]) for start <= i < stop, with the GIL released."""
    cdef Py_ssize_t i, j
    cdef Py_ssize_t num_sv = statevars.shape[0]
    cdef Py_ssize_t num_y = points.shape[1]
    cdef double* row
    if start < 0 or start > stop or stop > points.shape[0] or stop > out.shape[0]:
        raise IndexError('row range out of bounds')
    if stop == start:
        return
    row = <double*> malloc((num_sv + num_y) * sizeof(double))
    if row == NULL:
        raise MemoryError()
    with nogil:
        for j in range(num_sv):
            row[j] = statevars[j]
        for i in range(start, stop):
            for j in range(num_y):
                row[num_sv + j] = points[i, j]
            func.call(&out[i], row)
    free(row)
