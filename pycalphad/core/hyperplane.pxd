# distutils: language = c++
from libcpp.unordered_map cimport unordered_map
from libcpp.string cimport string
from libcpp.utility cimport pair

cdef class HullGridIndex:
    cdef double[:, ::1] _compositions_mv
    cdef double[::1] _energies_mv
    cdef const double* _compositions_ptr
    cdef const double* _energies_ptr
    cdef readonly Py_ssize_t num_points
    cdef readonly Py_ssize_t num_components
    cdef Py_ssize_t num_blocks
    cdef Py_ssize_t record_size
    cdef int* block_state
    cdef double* block_data
    cdef double* block_bounds
    cdef int* block_n_active
    cdef int* block_active_comps
    cdef readonly Py_ssize_t stat_iters
    cdef readonly Py_ssize_t stat_blocks_checked
    cdef readonly Py_ssize_t stat_blocks_evaled
    cdef readonly Py_ssize_t stat_memo_hits
    # Exact memo of driving-force searches, keyed by the bits of the potentials vector
    cdef unordered_map[string, pair[Py_ssize_t, double]] _memo
    cdef Py_ssize_t _memo_cap
    # Reusable scratch buffers for hyperplane_solve
    cdef Py_ssize_t _scratch_cap
    cdef int* _best_guess_simplex
    cdef int* _free_chempot_indices
    cdef int* _candidate_simplex
    cdef int* _int_tmp
    cdef double* _free_candidate_potentials
    cdef double* _candidate_potentials
    cdef double* _smallest_fractions
    cdef int* _trial_simplices
    cdef double* _fractions
    cdef double* _f_candidate_tieline
    cdef double* _f_coord_matrix
    cdef double* _target_point
    cdef double* _f_plane_matrix
    cdef double* _constraint_matrix
    cdef double* _constraint_rhs

    cdef inline void _eval_block(self, Py_ssize_t block_idx, const double* potentials,
                                 double potential_scale, bint potentials_bounded,
                                 double* lowest_df_io, Py_ssize_t* min_idx_io) noexcept nogil
    cdef Py_ssize_t find_lowest_df(self, const double* potentials,
                                   const int* simplex, Py_ssize_t simplex_size,
                                   double initial_best, double* out_lowest_df) noexcept nogil
    cpdef double hyperplane_solve(self,
                                  double[::1] chemical_potentials,
                                  size_t[::1] fixed_chempot_indices,
                                  double[:, ::1] fixed_lincomb_molefrac_coefs,
                                  double[::1] fixed_lincomb_molefrac_rhs,
                                  double[::1] result_fractions,
                                  int[::1] result_simplex) except *

cpdef double hyperplane(double[:,::1] compositions,
                        double[::1] energies,
                        double[::1] chemical_potentials,
                        size_t[::1] fixed_chempot_indices,
                        double[:, ::1] fixed_lincomb_molefrac_coefs,
                        double[::1] fixed_lincomb_molefrac_rhs,
                        double[::1] result_fractions,
                        int[::1] result_simplex) except *
