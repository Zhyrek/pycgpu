# distutils: language = c++
cimport numpy as np
import numpy as np
cimport cython
from libc.stdlib cimport malloc, free
from libc.math cimport fabs, fmax, INFINITY
from libcpp.string cimport string
from libcpp.utility cimport pair
from libcpp.unordered_map cimport unordered_map
from cython.operator cimport dereference as deref
cimport scipy.linalg.cython_lapack as cython_lapack

# Points are searched in blocks of consecutive grid points, each with a bounding box and a lower bound on
# its driving forces (extending the fork branch perf/hyperplane-pruning). MEMO_BYTES bounds the memo of
# search results that conditions sharing a grid slice reuse (see HullGridIndex.hyperplane_solve).
cdef enum:
    BLOCK_SIZE = 32
    MEMO_BYTES = 16 * 1024 * 1024
# Block states
cdef enum:
    BLOCK_UNSEEN = 0     # box not computed yet
    BLOCK_BOXED = 1      # box computed, no reference potentials yet
    BLOCK_BOUNDED = 2    # box and reference potentials available: can be skipped
    BLOCK_UNBOUNDED = 3  # non-finite or huge values: always evaluated
# Bounds are only used when all magnitudes are below this, so the bound arithmetic cannot overflow
cdef double BOUND_MAGNITUDE_LIMIT = 1e100
# Relative safety margin on bounds; many orders of magnitude above the rounding error of a driving force
cdef double BOUND_ROUNDING_MARGIN = 1e-9


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _solve(double* A, int N, double* x, int* ipiv) noexcept nogil:
    cdef int i
    cdef int info = 0
    cdef int NRHS = 1
    cython_lapack.dgesv(&N, &NRHS, A, &N, ipiv, x, &N, &info)
    # Special for our case: singular matrix results get set to a special value
    if info != 0:
        for i in range(N):
            x[i] = -1e19


@cython.boundscheck(False)
@cython.wraparound(False)
cdef double _min(const double* a, Py_ssize_t a_shape) noexcept nogil:
    cdef Py_ssize_t i
    cdef double result = 1e300
    for i in range(a_shape):
        if a[i] < result:
            result = a[i]
    return result


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _argmax(const double* a, Py_ssize_t a_shape) noexcept nogil:
    cdef Py_ssize_t i
    cdef Py_ssize_t result = 0
    cdef double highest = -1e30
    for i in range(a_shape):
        if a[i] > highest:
            highest = a[i]
            result = i
    return result


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int _hyperplane_coefficients(const double* compositions,
                                  Py_ssize_t num_components,
                                  const size_t* fixed_chempot_indices,
                                  Py_ssize_t num_fixed_chempots,
                                  const int* trial_simplex,
                                  Py_ssize_t simplex_size,
                                  double* out_plane_coefs,
                                  double* f_plane_matrix,
                                  int* int_tmp) noexcept nogil:
    cdef Py_ssize_t i, j
    cdef Py_ssize_t plane_rows = simplex_size + num_fixed_chempots
    if plane_rows != num_components:
        return -1
    for i in range(simplex_size):
        for j in range(num_components):
            f_plane_matrix[i + j*plane_rows] = compositions[trial_simplex[i]*num_components + j]
        out_plane_coefs[i] = 1
    for i in range(num_fixed_chempots):
        for j in range(num_components):
            f_plane_matrix[i + simplex_size + j*plane_rows] = 0
        f_plane_matrix[i + simplex_size + fixed_chempot_indices[i]*plane_rows] = 1
        out_plane_coefs[i + simplex_size] = 0
    _solve(f_plane_matrix, <int>plane_rows, out_plane_coefs, int_tmp)
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void hyperplane_coefficients(double[:,::1] compositions,
                                   size_t[::1] fixed_chempot_indices,
                                   int[::1] trial_simplex,
                                   double[::1] out_plane_coefs) except * nogil:
    cdef Py_ssize_t num_components = compositions.shape[1]
    cdef Py_ssize_t simplex_size = trial_simplex.shape[0]
    cdef Py_ssize_t num_fixed_chempots = fixed_chempot_indices.shape[0]
    cdef Py_ssize_t plane_rows = simplex_size + num_fixed_chempots
    if plane_rows != num_components:
        with gil:
            raise ValueError('Hyperplane coefficient matrix is not square')
    cdef double* f_plane_matrix = <double*>malloc(plane_rows * num_components * sizeof(double))
    cdef int* int_tmp = <int*>malloc(plane_rows * sizeof(int))
    cdef const double* comp_ptr = &compositions[0, 0] if compositions.shape[0] > 0 else NULL
    cdef const size_t* fixed_ptr = &fixed_chempot_indices[0] if num_fixed_chempots > 0 else NULL
    cdef const int* simplex_ptr = &trial_simplex[0] if simplex_size > 0 else NULL
    _hyperplane_coefficients(comp_ptr, num_components, fixed_ptr, num_fixed_chempots,
                             simplex_ptr, simplex_size, &out_plane_coefs[0],
                             f_plane_matrix, int_tmp)
    free(f_plane_matrix)
    free(int_tmp)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int _intersecting_point(const double* compositions,
                             Py_ssize_t num_components,
                             const size_t* fixed_chempot_indices,
                             Py_ssize_t num_fixed_chempots,
                             const int* trial_simplex,
                             Py_ssize_t simplex_size,
                             const double* fixed_lincomb_molefrac_coefs,
                             Py_ssize_t lincomb_stride,
                             const double* fixed_lincomb_molefrac_rhs,
                             Py_ssize_t num_lincomb,
                             double* out_intersecting_point,
                             double* f_plane_matrix,
                             double* constraint_matrix,
                             double* constraint_rhs,
                             int* int_tmp) noexcept nogil:
    cdef Py_ssize_t i, j
    cdef int err
    if simplex_size == 1:
        for i in range(num_components):
            out_intersecting_point[i] = compositions[trial_simplex[0]*num_components + i]
        return 0
    if (num_lincomb + 1 != num_components) and num_fixed_chempots > 0:
        return -2
    for i in range(num_components):
        out_intersecting_point[i] = 0.0
    err = _hyperplane_coefficients(compositions, num_components, fixed_chempot_indices, num_fixed_chempots,
                                   trial_simplex, simplex_size, out_intersecting_point,
                                   f_plane_matrix, int_tmp)
    if err != 0:
        return err
    for j in range(num_components):
        for i in range(num_lincomb):
            constraint_matrix[i + j*num_components] = fixed_lincomb_molefrac_coefs[i*lincomb_stride + j]
            constraint_rhs[i] = fixed_lincomb_molefrac_rhs[i]
        constraint_matrix[num_lincomb + j*num_components] = out_intersecting_point[j]
        constraint_rhs[num_lincomb] = 1.0
    _solve(constraint_matrix, <int>num_components, constraint_rhs, int_tmp)
    for i in range(num_components):
        out_intersecting_point[i] = constraint_rhs[i]
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void intersecting_point(double[:,::1] compositions,
                              size_t[::1] fixed_chempot_indices,
                              int[::1] trial_simplex,
                              double[:,::1] fixed_lincomb_molefrac_coefs,
                              double[::1] fixed_lincomb_molefrac_rhs,
                              double[::1] out_intersecting_point) except * nogil:
    cdef Py_ssize_t num_components = compositions.shape[1]
    cdef Py_ssize_t simplex_size = trial_simplex.shape[0]
    cdef Py_ssize_t num_fixed_chempots = fixed_chempot_indices.shape[0]
    cdef Py_ssize_t num_lincomb = fixed_lincomb_molefrac_rhs.shape[0]
    cdef Py_ssize_t lincomb_stride = fixed_lincomb_molefrac_coefs.shape[1]
    cdef const double* comp_ptr = &compositions[0, 0] if compositions.shape[0] > 0 else NULL
    cdef const size_t* fixed_ptr = &fixed_chempot_indices[0] if num_fixed_chempots > 0 else NULL
    cdef const int* simplex_ptr = &trial_simplex[0] if simplex_size > 0 else NULL
    cdef const double* coefs_ptr = &fixed_lincomb_molefrac_coefs[0, 0] if (fixed_lincomb_molefrac_coefs.shape[0] > 0 and lincomb_stride > 0) else NULL
    cdef const double* rhs_ptr = &fixed_lincomb_molefrac_rhs[0] if num_lincomb > 0 else NULL
    cdef double* f_plane_matrix = <double*>malloc(num_components * num_components * sizeof(double))
    cdef double* constraint_matrix = <double*>malloc((num_lincomb + 1) * num_components * sizeof(double))
    cdef double* constraint_rhs = <double*>malloc((num_lincomb + 1) * sizeof(double))
    cdef int* int_tmp = <int*>malloc(num_components * sizeof(int))
    cdef int err = _intersecting_point(comp_ptr, num_components, fixed_ptr, num_fixed_chempots,
                                       simplex_ptr, simplex_size, coefs_ptr, lincomb_stride,
                                       rhs_ptr, num_lincomb, &out_intersecting_point[0],
                                       f_plane_matrix, constraint_matrix, constraint_rhs, int_tmp)
    free(int_tmp)
    free(constraint_matrix)
    free(constraint_rhs)
    free(f_plane_matrix)
    if err == -1:
        with gil:
            raise ValueError('Hyperplane coefficient matrix is not square')
    elif err == -2:
        with gil:
            raise ValueError('Constraint matrix is not square')


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int _simplex_fractions(const double* compositions,
                            Py_ssize_t num_components,
                            const size_t* fixed_chempot_indices,
                            Py_ssize_t num_fixed_chempots,
                            const int* free_chempot_indices,
                            const int* trial_simplex,
                            Py_ssize_t simplex_size,
                            const double* fixed_lincomb_molefrac_coefs,
                            Py_ssize_t lincomb_stride,
                            const double* fixed_lincomb_molefrac_rhs,
                            Py_ssize_t num_lincomb,
                            bint use_precomputed_target,
                            double* target_point,
                            double* out_fractions,
                            double* f_coord_matrix,
                            double* f_plane_matrix,
                            double* constraint_matrix,
                            double* constraint_rhs,
                            int* int_tmp) noexcept nogil:
    cdef Py_ssize_t i, j
    cdef int err
    if not use_precomputed_target:
        err = _intersecting_point(compositions, num_components, fixed_chempot_indices, num_fixed_chempots,
                                  trial_simplex, simplex_size, fixed_lincomb_molefrac_coefs, lincomb_stride,
                                  fixed_lincomb_molefrac_rhs, num_lincomb, target_point,
                                  f_plane_matrix, constraint_matrix, constraint_rhs, int_tmp)
        if err != 0:
            return err
    for j in range(simplex_size):
        for i in range(simplex_size):
            f_coord_matrix[j + simplex_size*i] = compositions[trial_simplex[i]*num_components + free_chempot_indices[j]]
        out_fractions[j] = target_point[free_chempot_indices[j]]
    _solve(f_coord_matrix, <int>simplex_size, out_fractions, int_tmp)
    return 0


cdef extern from *:
    """
    /* Multiply-add rounded as compilers contract it on targets with FMA instructions */
    #if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
    #define PYCALPHAD_HULL_MULADD(a, b, c) fma((a), (b), (c))
    #else
    #define PYCALPHAD_HULL_MULADD(a, b, c) ((a) * (b) + (c))
    #endif
    """
    double PYCALPHAD_HULL_MULADD(double a, double b, double c) noexcept nogil


# The energy of the final simplex. The original's loop compiled to a chain of fused multiply-adds
# (Apple clang, arm64), while an inlined copy of the same source here compiled to separate multiplies
# and adds, which round differently in the last bit; so the rounding is made explicit.
@cython.boundscheck(False)
@cython.wraparound(False)
cdef double _simplex_energy(const double* energies, const double* fractions, const int* simplex,
                            Py_ssize_t simplex_size) noexcept nogil:
    cdef Py_ssize_t i
    cdef double out_energy = 0
    for i in range(simplex_size):
        out_energy = PYCALPHAD_HULL_MULADD(fractions[i], energies[simplex[i]], out_energy)
    return out_energy


# Keep this loop's shape exactly as in the original full scan (a contiguous loop over all components),
# so the compiler treats it the same way. With Apple clang on arm64, for example, it vectorizes the loop
# in groups of 8 components (each product rounded, then subtracted in order) and fuses multiply and
# subtract (FMA) for the remainder. A loop of another shape, such as one over only the nonzero
# components, is rounded differently in the last bit, and that can break a near-tie between two points
# the other way (seen with the 24-component mc_fecocrnbti system).
@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double driving_force_of(double energy, const double* composition, const double* potentials,
                                    Py_ssize_t num_components) noexcept nogil:
    cdef Py_ssize_t comp_idx
    cdef double driving_force = energy
    for comp_idx in range(num_components):
        driving_force -= potentials[comp_idx] * composition[comp_idx]
    return driving_force


# Block record layout (record_size = 3*N + 4 doubles, N components):
#   [0, N) smallest and [N, 2N) largest composition of each component over the block;
#   [2N, 3N) reference potentials p0; [3N] lower bound L0 on every driving force at p0;
#   [3N+1] rounding slope, times the potential scale; [3N+2] largest |energy|; [3N+3] sum of largest |x|.
# At potentials p, df_i(p) = df_i(p0) - sum_c (p_c - p0_c) x_ic >= L0 - sum_c max over the box of (p_c - p0_c) x_c.
@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double compute_record_bound(const double* record, Py_ssize_t num_components,
                                        const double* potentials, double potential_scale,
                                        const int* active_comps, int n_active) noexcept nogil:
    cdef Py_ssize_t k, comp_idx
    cdef double delta
    cdef double bound = record[3*num_components] - record[3*num_components + 1] * potential_scale
    for k in range(n_active):
        comp_idx = active_comps[k]
        delta = potentials[comp_idx] - record[2*num_components + comp_idx]
        bound -= delta * (record[num_components + comp_idx] if delta > 0.0 else record[comp_idx])
    return bound


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint compute_block_box(const double* compositions, const double* energies, Py_ssize_t num_components,
                            Py_ssize_t block_start, Py_ssize_t block_stop, double* block_record,
                            int* active_comps_out, int* n_active_out) noexcept nogil:
    cdef Py_ssize_t idx, comp_idx
    cdef const double* row
    cdef double value, e
    cdef double energy_scale = 0.0
    cdef double composition_scale = 0.0
    cdef bint bounded = True
    cdef int n_active = 0

    row = &compositions[block_start * num_components]
    e = energies[block_start]
    bounded &= fabs(e) < BOUND_MAGNITUDE_LIMIT
    energy_scale = fabs(e)
    for comp_idx in range(num_components):
        value = row[comp_idx]
        bounded &= fabs(value) < BOUND_MAGNITUDE_LIMIT
        block_record[comp_idx] = value
        block_record[num_components + comp_idx] = value

    for idx in range(block_start + 1, block_stop):
        e = energies[idx]
        bounded &= fabs(e) < BOUND_MAGNITUDE_LIMIT
        energy_scale = fmax(energy_scale, fabs(e))
        row = &compositions[idx * num_components]
        for comp_idx in range(num_components):
            value = row[comp_idx]
            bounded &= fabs(value) < BOUND_MAGNITUDE_LIMIT
            if value < block_record[comp_idx]:
                block_record[comp_idx] = value
            if value > block_record[num_components + comp_idx]:
                block_record[num_components + comp_idx] = value

    for comp_idx in range(num_components):
        composition_scale += fmax(fabs(block_record[comp_idx]), fabs(block_record[num_components + comp_idx]))
        if block_record[comp_idx] != 0.0 or block_record[num_components + comp_idx] != 0.0:
            active_comps_out[n_active] = <int>comp_idx
            n_active += 1

    block_record[3*num_components + 2] = energy_scale
    block_record[3*num_components + 3] = composition_scale
    n_active_out[0] = n_active
    return bounded


@cython.boundscheck(False)
@cython.wraparound(False)
cdef class HullGridIndex:
    """
    Search index over one grid slice (fixed state variables): block bounding boxes, block lower bounds
    on the driving force, and scratch buffers for repeated hull solves over many conditions.

    Results are identical to a plain scan over all points:
    - a block is skipped only when a lower bound on its driving forces, made conservative by a relative
      rounding margin far above the rounding error of a driving force, exceeds the best value found so far;
    - every evaluated point uses the same arithmetic as the plain scan (see driving_force_of);
    - ties go to the lowest point index, as in the plain scan.
    The index keeps references to the grid arrays, which must not change while it is in use.
    """
    def __cinit__(self, double[:, ::1] compositions, double[::1] energies):
        cdef Py_ssize_t i
        self._compositions_mv = compositions
        self._energies_mv = energies
        self.num_points = compositions.shape[0]
        self.num_components = compositions.shape[1]
        self._compositions_ptr = &compositions[0, 0] if self.num_points > 0 else NULL
        self._energies_ptr = &energies[0] if self.num_points > 0 else NULL
        self.num_blocks = (self.num_points + BLOCK_SIZE - 1) // BLOCK_SIZE
        self.record_size = 3 * self.num_components + 4
        self.stat_iters = 0
        self.stat_blocks_checked = 0
        self.stat_blocks_evaled = 0
        self.stat_memo_hits = 0

        cdef Py_ssize_t N = max(self.num_components, 1)
        # Bound the memo to roughly MEMO_BYTES of keys and nodes
        self._memo_cap = max(4096, MEMO_BYTES // (64 + 8 * N))
        cdef Py_ssize_t nb = max(self.num_blocks, 1)
        self.block_state = <int*>malloc(nb * sizeof(int))
        self.block_data = <double*>malloc(nb * self.record_size * sizeof(double))
        self.block_bounds = <double*>malloc(nb * sizeof(double))
        self.block_n_active = <int*>malloc(nb * sizeof(int))
        self.block_active_comps = <int*>malloc(nb * N * sizeof(int))
        for i in range(self.num_blocks):
            self.block_state[i] = BLOCK_UNSEEN

        self._scratch_cap = N + 1
        self._best_guess_simplex = <int*>malloc(N * sizeof(int))
        self._free_chempot_indices = <int*>malloc(N * sizeof(int))
        self._candidate_simplex = <int*>malloc(N * sizeof(int))
        self._int_tmp = <int*>malloc(N * sizeof(int))
        self._free_candidate_potentials = <double*>malloc(N * sizeof(double))
        self._candidate_potentials = <double*>malloc(N * sizeof(double))
        self._smallest_fractions = <double*>malloc(N * sizeof(double))
        self._trial_simplices = <int*>malloc(N * N * sizeof(int))
        self._fractions = <double*>malloc(N * N * sizeof(double))
        self._f_candidate_tieline = <double*>malloc(N * N * sizeof(double))
        self._f_coord_matrix = <double*>malloc(N * N * sizeof(double))
        self._target_point = <double*>malloc(N * sizeof(double))
        self._f_plane_matrix = <double*>malloc(N * N * sizeof(double))
        self._constraint_matrix = <double*>malloc(self._scratch_cap * N * sizeof(double))
        self._constraint_rhs = <double*>malloc(self._scratch_cap * sizeof(double))

    def __dealloc__(self):
        free(self.block_state)
        free(self.block_data)
        free(self.block_bounds)
        free(self.block_n_active)
        free(self.block_active_comps)
        free(self._best_guess_simplex)
        free(self._free_chempot_indices)
        free(self._candidate_simplex)
        free(self._int_tmp)
        free(self._free_candidate_potentials)
        free(self._candidate_potentials)
        free(self._smallest_fractions)
        free(self._trial_simplices)
        free(self._fractions)
        free(self._f_candidate_tieline)
        free(self._f_coord_matrix)
        free(self._target_point)
        free(self._f_plane_matrix)
        free(self._constraint_matrix)
        free(self._constraint_rhs)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef inline void _eval_block(self, Py_ssize_t block_idx, const double* potentials,
                                 double potential_scale, bint potentials_bounded,
                                 double* lowest_df_io, Py_ssize_t* min_idx_io) noexcept nogil:
        """Evaluate every point of one block, update the incumbent, and store the block's lower bound
        (its minimum driving force less a rounding margin) at these reference potentials."""
        cdef Py_ssize_t idx, comp_idx, block_start, block_stop, block_min_idx
        cdef Py_ssize_t num_points = self.num_points
        cdef Py_ssize_t num_components = self.num_components
        cdef Py_ssize_t record_size = self.record_size
        cdef const double* compositions = self._compositions_ptr
        cdef const double* energies = self._energies_ptr
        cdef double* block_record = &self.block_data[block_idx * record_size]
        cdef int* active_comps = &self.block_active_comps[block_idx * num_components]
        cdef int state = self.block_state[block_idx]
        cdef int n_active
        cdef double driving_force, block_lowest_df

        self.stat_blocks_evaled += 1
        block_start = block_idx * BLOCK_SIZE
        block_stop = block_start + BLOCK_SIZE
        if block_stop > num_points:
            block_stop = num_points
        if state == BLOCK_UNSEEN:
            if compute_block_box(compositions, energies, num_components, block_start, block_stop,
                                 block_record, active_comps, &self.block_n_active[block_idx]):
                state = BLOCK_BOXED
            else:
                state = BLOCK_UNBOUNDED
            self.block_state[block_idx] = state
        block_lowest_df = INFINITY
        block_min_idx = -1
        for idx in range(block_start, block_stop):
            driving_force = driving_force_of(energies[idx], &compositions[idx*num_components],
                                             potentials, num_components)
            if driving_force < block_lowest_df:
                block_lowest_df = driving_force
                block_min_idx = idx
        if block_lowest_df < lowest_df_io[0] or (block_lowest_df == lowest_df_io[0] and block_min_idx < min_idx_io[0]):
            lowest_df_io[0] = block_lowest_df
            min_idx_io[0] = block_min_idx
        if potentials_bounded and state != BLOCK_UNBOUNDED:
            self.block_state[block_idx] = BLOCK_BOUNDED
            block_record[3*num_components] = block_lowest_df - 2.0 * BOUND_ROUNDING_MARGIN * (
                block_record[3*num_components + 2] + block_record[3*num_components + 3] * potential_scale)
            block_record[3*num_components + 1] = 2.0 * BOUND_ROUNDING_MARGIN * block_record[3*num_components + 3]
            for comp_idx in range(num_components):
                block_record[2*num_components + comp_idx] = potentials[comp_idx]

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef Py_ssize_t find_lowest_df(self, const double* potentials,
                                   const int* simplex, Py_ssize_t simplex_size,
                                   double initial_best, double* out_lowest_df) noexcept nogil:
        cdef Py_ssize_t i, idx, comp_idx, block_idx, best_idx
        cdef Py_ssize_t num_points = self.num_points
        cdef Py_ssize_t num_components = self.num_components
        cdef Py_ssize_t num_blocks = self.num_blocks
        cdef Py_ssize_t record_size = self.record_size
        cdef const double* compositions = self._compositions_ptr
        cdef const double* energies = self._energies_ptr
        cdef Py_ssize_t min_idx = -1
        cdef double lowest_df = initial_best
        cdef double driving_force, bound, best_bound
        cdef double potential_scale = 0.0
        cdef bint potentials_bounded = True

        if simplex != NULL:
            for i in range(simplex_size):
                idx = simplex[i]
                if idx < 0 or idx >= num_points:
                    continue
                driving_force = driving_force_of(energies[idx], &compositions[idx*num_components], potentials, num_components)
                if driving_force < lowest_df or (driving_force == lowest_df and idx < min_idx):
                    lowest_df = driving_force
                    min_idx = idx

        for comp_idx in range(num_components):
            if not (fabs(potentials[comp_idx]) < BOUND_MAGNITUDE_LIMIT):
                potentials_bounded = False
            elif fabs(potentials[comp_idx]) > potential_scale:
                potential_scale = fabs(potentials[comp_idx])

        # Bound every block, evaluate the block with the lowest bound first to get a good incumbent,
        # then evaluate every block whose bound does not exceed the incumbent (ties included)
        self.stat_blocks_checked += num_blocks
        best_idx = -1
        best_bound = INFINITY
        for block_idx in range(num_blocks):
            if self.block_state[block_idx] == BLOCK_BOUNDED and potentials_bounded:
                bound = compute_record_bound(
                    &self.block_data[block_idx * record_size], num_components, potentials, potential_scale,
                    &self.block_active_comps[block_idx * num_components], self.block_n_active[block_idx])
                self.block_bounds[block_idx] = bound
            else:
                bound = -INFINITY
                self.block_bounds[block_idx] = bound
            if bound < best_bound:
                best_bound = bound
                best_idx = block_idx
        if best_idx >= 0 and self.block_bounds[best_idx] <= lowest_df:
            self._eval_block(best_idx, potentials, potential_scale, potentials_bounded, &lowest_df, &min_idx)
        for block_idx in range(num_blocks):
            if block_idx == best_idx:
                continue
            if self.block_bounds[block_idx] > lowest_df:
                continue
            self._eval_block(block_idx, potentials, potential_scale, potentials_bounded, &lowest_df, &min_idx)

        out_lowest_df[0] = lowest_df
        return min_idx

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef double hyperplane_solve(self,
                                  double[::1] chemical_potentials,
                                  size_t[::1] fixed_chempot_indices,
                                  double[:, ::1] fixed_lincomb_molefrac_coefs,
                                  double[::1] fixed_lincomb_molefrac_rhs,
                                  double[::1] result_fractions,
                                  int[::1] result_simplex) except *:
        cdef Py_ssize_t num_components = self.num_components
        cdef Py_ssize_t num_fixed_chempots = fixed_chempot_indices.shape[0]
        cdef Py_ssize_t simplex_size = num_components - num_fixed_chempots
        cdef Py_ssize_t num_lincomb = fixed_lincomb_molefrac_rhs.shape[0]
        cdef Py_ssize_t lincomb_stride = fixed_lincomb_molefrac_coefs.shape[1]
        cdef Py_ssize_t fixed_index = 0
        cdef Py_ssize_t saved_trial = 0
        cdef Py_ssize_t min_df
        cdef int max_iterations = 1000
        cdef int iterations = 0
        cdef Py_ssize_t i, j, idx, ici, simplex_idx, trial_idx, chempot_idx
        cdef bint skip_index = False
        cdef bint use_precomputed_target = False
        cdef double lowest_df = 0.0
        cdef double out_energy = 0.0
        cdef int err = 0
        cdef string memo_key
        cdef unordered_map[string, pair[Py_ssize_t, double]].iterator memo_it

        if num_lincomb + 1 > self._scratch_cap:
            free(self._constraint_matrix)
            free(self._constraint_rhs)
            self._scratch_cap = num_lincomb + 1
            self._constraint_matrix = <double*>malloc(self._scratch_cap * max(num_components, 1) * sizeof(double))
            self._constraint_rhs = <double*>malloc(self._scratch_cap * sizeof(double))

        cdef const double* compositions_ptr = self._compositions_ptr
        cdef const double* energies_ptr = self._energies_ptr
        cdef double* chempots_ptr = &chemical_potentials[0] if chemical_potentials.shape[0] > 0 else NULL
        cdef const size_t* fixed_ptr = &fixed_chempot_indices[0] if num_fixed_chempots > 0 else NULL
        cdef const double* coefs_ptr = &fixed_lincomb_molefrac_coefs[0, 0] if (fixed_lincomb_molefrac_coefs.shape[0] > 0 and lincomb_stride > 0) else NULL
        cdef const double* rhs_ptr = &fixed_lincomb_molefrac_rhs[0] if num_lincomb > 0 else NULL
        cdef double* result_fracs_ptr = &result_fractions[0] if result_fractions.shape[0] > 0 else NULL
        cdef int* result_simplex_ptr = &result_simplex[0] if result_simplex.shape[0] > 0 else NULL

        cdef int* best_guess_simplex = self._best_guess_simplex
        cdef int* free_chempot_indices = self._free_chempot_indices
        cdef int* candidate_simplex = self._candidate_simplex
        cdef int* int_tmp = self._int_tmp
        cdef double* free_candidate_potentials = self._free_candidate_potentials
        cdef double* candidate_potentials = self._candidate_potentials
        cdef double* smallest_fractions = self._smallest_fractions
        cdef int* trial_simplices = self._trial_simplices
        cdef double* fractions = self._fractions
        cdef double* f_candidate_tieline = self._f_candidate_tieline
        cdef double* f_coord_matrix = self._f_coord_matrix
        cdef double* target_point = self._target_point
        cdef double* f_plane_matrix = self._f_plane_matrix
        cdef double* constraint_matrix = self._constraint_matrix
        cdef double* constraint_rhs = self._constraint_rhs
        # The simplex fractions use the free components in the iteration order of a Python set difference,
        # as the original implementation did; this differs from sorted order for some fixed-potential cases.
        cdef int[::1] fraction_free_indices_mv
        cdef const int* fraction_free_indices = free_chempot_indices
        if num_fixed_chempots > 0:
            fraction_free_indices_mv = np.array(list(set(range(num_components)) - set(fixed_chempot_indices)), dtype=np.intc)
            if fraction_free_indices_mv.shape[0] != simplex_size:
                raise ValueError('Fixed chemical potential indices must be distinct component indices')
            fraction_free_indices = &fraction_free_indices_mv[0] if simplex_size > 0 else NULL

        with nogil:
            for i in range(num_components):
                skip_index = False
                for j in range(num_fixed_chempots):
                    if <size_t>i == fixed_ptr[j]:
                        skip_index = True
                if not skip_index:
                    best_guess_simplex[fixed_index] = <int>i
                    fixed_index += 1
            for i in range(simplex_size):
                free_chempot_indices[i] = best_guess_simplex[i]
                candidate_simplex[i] = best_guess_simplex[i]
            for ici in range(num_fixed_chempots):
                chempot_idx = <Py_ssize_t>fixed_ptr[ici]
                candidate_potentials[chempot_idx] = chempots_ptr[chempot_idx]
            for i in range(simplex_size):
                for j in range(simplex_size):
                    trial_simplices[i*simplex_size + j] = best_guess_simplex[j]

            if num_fixed_chempots == 0 and simplex_size > 1 and num_lincomb == num_components:
                use_precomputed_target = True
                for j in range(num_components):
                    for i in range(num_components):
                        constraint_matrix[i + j*num_components] = coefs_ptr[i*lincomb_stride + j]
                for i in range(num_components):
                    constraint_rhs[i] = rhs_ptr[i]
                _solve(constraint_matrix, <int>num_components, constraint_rhs, int_tmp)
                for i in range(num_components):
                    target_point[i] = constraint_rhs[i]

            while iterations < max_iterations:
                iterations += 1

                if iterations == 1:
                    for simplex_idx in range(simplex_size):
                        fractions[simplex_idx] = 0.0
                    err = _simplex_fractions(compositions_ptr, num_components, fixed_ptr, num_fixed_chempots,
                                             fraction_free_indices, &trial_simplices[0], simplex_size,
                                             coefs_ptr, lincomb_stride, rhs_ptr, num_lincomb,
                                             use_precomputed_target, target_point, &fractions[0],
                                             f_coord_matrix, f_plane_matrix, constraint_matrix, constraint_rhs, int_tmp)
                    if err != 0:
                        break
                    smallest_fractions[0] = _min(&fractions[0], simplex_size)
                    saved_trial = 0
                else:
                    for trial_idx in range(simplex_size):
                        for simplex_idx in range(simplex_size):
                            fractions[trial_idx*simplex_size + simplex_idx] = 0.0
                        err = _simplex_fractions(compositions_ptr, num_components, fixed_ptr, num_fixed_chempots,
                                                 fraction_free_indices, &trial_simplices[trial_idx*simplex_size], simplex_size,
                                                 coefs_ptr, lincomb_stride, rhs_ptr, num_lincomb,
                                                 use_precomputed_target, target_point, &fractions[trial_idx*simplex_size],
                                                 f_coord_matrix, f_plane_matrix, constraint_matrix, constraint_rhs, int_tmp)
                        if err != 0:
                            break
                        smallest_fractions[trial_idx] = _min(&fractions[trial_idx*simplex_size], simplex_size)
                    if err != 0:
                        break
                    saved_trial = _argmax(smallest_fractions, simplex_size)

                if smallest_fractions[saved_trial] < -simplex_size:
                    break
                for i in range(simplex_size):
                    candidate_simplex[i] = trial_simplices[saved_trial*simplex_size + i]
                for i in range(simplex_size):
                    idx = candidate_simplex[i]
                    for ici in range(simplex_size):
                        chempot_idx = free_chempot_indices[ici]
                        f_candidate_tieline[i + simplex_size*ici] = compositions_ptr[idx*num_components + chempot_idx]
                    free_candidate_potentials[i] = energies_ptr[idx]
                    for ici in range(num_fixed_chempots):
                        chempot_idx = <Py_ssize_t>fixed_ptr[ici]
                        free_candidate_potentials[i] -= chempots_ptr[chempot_idx] * compositions_ptr[idx*num_components + chempot_idx]
                _solve(f_candidate_tieline, <int>simplex_size, free_candidate_potentials, int_tmp)
                if free_candidate_potentials[0] == -1e19:
                    break
                for ici in range(simplex_size):
                    candidate_potentials[free_chempot_indices[ici]] = free_candidate_potentials[ici]
                # The search result depends only on the potentials (the global minimum, first index on ties),
                # and conditions on the same grid often reach identical potentials, notably while artificial
                # vertices remain in the simplex. Reuse such results exactly.
                memo_key.assign(<const char*>candidate_potentials, num_components * sizeof(double))
                memo_it = self._memo.find(memo_key)
                if memo_it != self._memo.end():
                    min_df = deref(memo_it).second.first
                    lowest_df = deref(memo_it).second.second
                    self.stat_memo_hits += 1
                else:
                    min_df = self.find_lowest_df(candidate_potentials, candidate_simplex, simplex_size, 1e10, &lowest_df)
                    if <Py_ssize_t>self._memo.size() < self._memo_cap:
                        self._memo.insert(pair[string, pair[Py_ssize_t, double]](memo_key, pair[Py_ssize_t, double](min_df, lowest_df)))
                for i in range(simplex_size):
                    best_guess_simplex[i] = candidate_simplex[i]
                for i in range(simplex_size):
                    for j in range(simplex_size):
                        trial_simplices[i*simplex_size + j] = best_guess_simplex[j]

                for i in range(simplex_size):
                    trial_simplices[i*simplex_size + i] = <int>min_df
                if lowest_df > -1e-8:
                    break

            self.stat_iters += iterations
            if err == 0:
                out_energy = _simplex_energy(energies_ptr, &fractions[saved_trial*simplex_size],
                                             best_guess_simplex, simplex_size)
                for i in range(simplex_size):
                    result_fracs_ptr[i] = fractions[saved_trial*simplex_size + i]
                for ici in range(simplex_size):
                    chempot_idx = free_chempot_indices[ici]
                    chempots_ptr[chempot_idx] = free_candidate_potentials[ici]
                    result_simplex_ptr[ici] = best_guess_simplex[ici]

        if err == -1:
            raise ValueError('Hyperplane coefficient matrix is not square')
        elif err == -2:
            raise ValueError('Constraint matrix is not square')

        result_fractions[simplex_size:] = 0.0
        result_simplex[simplex_size:] = 0
        return out_energy


@cython.boundscheck(False)
cpdef double hyperplane(double[:,::1] compositions,
                        double[::1] energies,
                        double[::1] chemical_potentials,
                        size_t[::1] fixed_chempot_indices,
                        double[:, ::1] fixed_lincomb_molefrac_coefs,
                        double[::1] fixed_lincomb_molefrac_rhs,
                        double[::1] result_fractions,
                        int[::1] result_simplex) except *:
    cdef HullGridIndex index = HullGridIndex(compositions, energies)
    return index.hyperplane_solve(chemical_potentials, fixed_chempot_indices,
                                  fixed_lincomb_molefrac_coefs, fixed_lincomb_molefrac_rhs,
                                  result_fractions, result_simplex)
