cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.constants import MIN_SITE_FRACTION as _MIN_SITE_FRACTION
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.stdlib cimport malloc, free
from libc.string cimport memset, memcpy
from libc.math cimport isnan, INFINITY
from libc.float cimport DBL_EPSILON

cdef int _LSTSQ_SMLSIZ = 50  # this is a guess
cdef int _LSTSQ_NLVL = 10  # this is also a guess

cdef inline int lstsq_lwork_for(int N) noexcept nogil:
    return 12*N + 2*N*_LSTSQ_SMLSIZ + 8*N*_LSTSQ_NLVL + N + (_LSTSQ_SMLSIZ+1)*(_LSTSQ_SMLSIZ+1)

cdef inline int lstsq_liwork_for(int N) noexcept nogil:
    return 3*N*_LSTSQ_NLVL + 11*N + 1

@cython.boundscheck(False)
@cython.wraparound(False)
cdef void lstsq_buf(double *A, int M, int N, double* x, double rcond,
                    double* work, int lwork, int* iwork, double* singular_values) noexcept nogil:
    # Note: This function will destroy input matrix A
    cdef int i
    cdef int LDB = max(M, N)
    cdef int NRHS = 1
    cdef int info = 0
    cdef int rank = 0
    cdef bint ok = True

    for i in range(M*N):
        if isnan(A[i]):
            ok = False
            break

    if not ok:
        for i in range(N):
            x[i] = 0
    else:
        cython_lapack.dgelsd(&M, &N, &NRHS, A, &M, x, &LDB, singular_values, &rcond, &rank,
                            work, &lwork, iwork, &info)
    if info != 0:
        for i in range(N):
            x[i] = -1e19

@cython.boundscheck(False)
cdef void lstsq(double *A, int M, int N, double* x, double rcond) noexcept nogil:
    cdef int lwork = lstsq_lwork_for(N)
    cdef int liwork = lstsq_liwork_for(N)
    cdef double* work = <double*>malloc(lwork * sizeof(double))
    cdef int* iwork = <int*>malloc(liwork * sizeof(int))
    cdef double* singular_values = <double*>malloc(N * sizeof(double))
    lstsq_buf(A, M, N, x, rcond, work, lwork, iwork, singular_values)
    free(iwork)
    free(singular_values)
    free(work)

cpdef void lstsq_check_infeasible(double[:,::] A, double[::] b, double[::] out_x):
    # Note: This function will destroy input matrix A
    A_copy = np.copy(A)
    b_copy = np.copy(b)
    lstsq(&A[0,0], A.shape[0], A.shape[1],
        &out_x[0], 1e-16)
    residual = np.sum(np.square(np.dot(A_copy, out_x) - b_copy))
    if residual > 1e-6:
        # lstsq solution is spurious; throw it away
        out_x[:] = np.nan

@cython.boundscheck(False)
@cython.wraparound(False)
cdef void invert_matrix_buf(double *A, int N, int* ipiv, double* work) noexcept nogil:
    "A will be overwritten. work must hold N doubles."
    cdef int info = 0
    cdef int i
    cdef int N2 = N * N
    cdef bint isfinite = True

    for i in range(N2):
        if isnan(A[i]):
            isfinite = False
            break

    if not isfinite:
        memset(A, 0, N2 * sizeof(double))
    else:
        cython_lapack.dgetrf(&N, &N, A, &N, ipiv, &info)
        cython_lapack.dgetri(&N, A, &N, ipiv, work, &N, &info)

    if info != 0:
        for i in range(N2):
            A[i] = -1e19

@cython.boundscheck(False)
cdef void compute_phase_matrix(double[:,::1] phase_matrix, double[:,::1] hess,
                               double[:, ::1] cons_jac_tmp, double[:, ::1] phase_local_jac_tmp,
                               double[:, ::1] mass_hess_tmp,
                               CompositionSet compset, int num_statevars, double[::1] chemical_potentials,
                               double[::1] phase_dof) noexcept nogil:
    "Compute the LHS of Eq. 41, Sundman 2015."
    cdef int comp_idx, i, j
    cdef int num_components = chemical_potentials.shape[0]
    compset.phase_record.solver_internal_cons_jac(&cons_jac_tmp[0, 0], &phase_dof[0])
    if compset.num_phase_local_conditions > 0:
        compset.phase_record.call_function(compset.phase_local_cons_jac, &phase_local_jac_tmp[0, 0], &phase_dof[0])

    for i in range(compset.phase_record.phase_dof):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[i, j] = hess[num_statevars+i, num_statevars+j]

    # Special case for ionic liquids where P/Q make the moles non-linear in the
    # site fractions. Eq. 37 of Sundman only does a Taylor expansion of G, but for this
    # model we should also linearize the $\partial M / \partial y$ term by an expansion.
    # This introduces chemical potentials into the phase matrix and we use the ones
    # from the previous iteration.
    if compset.phase_record._formula_moles_linear:
        # The Hessians of the moles are identically zero here, so they are not evaluated.
        # The update is kept, so that the result is the same bit for bit (signed zeros, NaN).
        for comp_idx in range(num_components):
            for i in range(compset.phase_record.phase_dof):
                for j in range(compset.phase_record.phase_dof):
                    phase_matrix[i, j] -= chemical_potentials[comp_idx] * 0.0
    else:
        for comp_idx in range(num_components):
            compset.phase_record.solver_formulamole_hess(&mass_hess_tmp[0, 0], &phase_dof[0], comp_idx)
            for i in range(compset.phase_record.phase_dof):
                for j in range(compset.phase_record.phase_dof):
                    phase_matrix[i, j] -= chemical_potentials[comp_idx] * mass_hess_tmp[num_statevars+i, num_statevars+j]

    for i in range(compset.phase_record.num_internal_cons):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[compset.phase_record.phase_dof+i, j] = cons_jac_tmp[i, num_statevars+j]
            phase_matrix[j, compset.phase_record.phase_dof+i] = cons_jac_tmp[i, num_statevars+j]

    for i in range(compset.num_phase_local_conditions):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[compset.phase_record.phase_dof+compset.phase_record.num_internal_cons+i, j] = phase_local_jac_tmp[i, num_statevars+j]
            phase_matrix[j, compset.phase_record.phase_dof+compset.phase_record.num_internal_cons+i] = phase_local_jac_tmp[i, num_statevars+j]


cdef int write_row_stable_phase(double* out_row, int row_stride, double* out_rhs, int[::1] free_chemical_potential_indices,
                                int[::1] free_stable_compset_indices, int[::1] free_statevar_indices,
                                int[::1] fixed_chemical_potential_indices, double[::1] chemical_potentials,
                                double[:, ::1] masses, double[::1] grad, double energy) except -1 nogil:
    # 1a. This phase row: free chemical potentials
    cdef int free_variable_column_offset = 0
    cdef int chempot_idx, statevar_idx, i
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        out_row[(free_variable_column_offset + i) * row_stride] = masses[chempot_idx, 0]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 1a. This phase row: free stable composition sets = zero contribution
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 1a. This phase row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        out_row[(free_variable_column_offset + i) * row_stride] = -grad[statevar_idx]
    out_rhs[0] = energy
    # 4. Subtract fixed chemical potentials from each phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        out_rhs[0] -= masses[chempot_idx, 0] * chemical_potentials[chempot_idx]
    return 0

cdef int write_row_fixed_mole_fraction(double* out_row, int row_stride, double* out_rhs, int component_idx,
                                       int[::1] free_chemical_potential_indices, int[::1] free_stable_compset_indices,
                                       int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                                       double[::1] chemical_potentials,
                                       double [::1] system_mole_fractions, double current_system_amount,
                                       double[:, ::1] mass_jac, double[:, ::1] c_component,
                                       double[:, ::1] c_statevars, double[::1] c_G, double[:, ::1] masses,
                                       double moles_normalization, double[::1] moles_normalization_grad,
                                       double[::1] phase_amt, int idx, double prefactor) except -1 nogil:
    if prefactor == 0.0:
        return 0
    cdef int free_variable_column_offset = 0
    cdef int num_statevars = c_statevars.shape[1]
    cdef int chempot_idx, compset_idx, statevar_idx, i, j
    # 2a. This component row: free chemical potentials
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        for j in range(c_component.shape[1]):
            out_row[(free_variable_column_offset + i) * row_stride] += prefactor * \
                (phase_amt[idx]/current_system_amount) * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
        for j in range(c_component.shape[1]):
            out_row[(free_variable_column_offset + i) * row_stride] += prefactor * \
                (phase_amt[idx]/current_system_amount) * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_component[chempot_idx, j]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 2a. This component row: free stable composition sets
    for i in range(free_stable_compset_indices.shape[0]):
        compset_idx = free_stable_compset_indices[i]
        # Only fill this out if the current idx is equal to a free composition set
        if compset_idx == idx:
            out_row[(free_variable_column_offset + i) * row_stride] += prefactor * \
                (1./current_system_amount)*(masses[component_idx, 0] - system_mole_fractions[component_idx] * moles_normalization)
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 2a. This component row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        for j in range(c_statevars.shape[0]):
            out_row[(free_variable_column_offset + i) * row_stride] += prefactor * \
                (phase_amt[idx]/current_system_amount) * mass_jac[component_idx, num_statevars+j] * c_statevars[j, statevar_idx]
        for j in range(c_statevars.shape[0]):
            out_row[(free_variable_column_offset + i) * row_stride] += prefactor * \
                (phase_amt[idx]/current_system_amount) * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_statevars[j, statevar_idx]
    # 3.
    for j in range(c_G.shape[0]):
        out_rhs[0] += -prefactor * (phase_amt[idx]/current_system_amount) * \
            mass_jac[component_idx, num_statevars+j] * c_G[j]
    for j in range(c_G.shape[0]):
        out_rhs[0] += -prefactor * (phase_amt[idx]/current_system_amount) * \
            (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_G[j]
    # 4. Subtract fixed chemical potentials from phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        # 5. Subtract fixed chemical potentials from fixed component RHS
        for j in range(c_component.shape[1]):
            out_rhs[0] -= prefactor * (phase_amt[idx]/current_system_amount) * chemical_potentials[
                chempot_idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
        for j in range(c_component.shape[1]):
            out_rhs[0] -= prefactor * (phase_amt[idx]/current_system_amount) * chemical_potentials[
                chempot_idx] * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_component[chempot_idx, j]
    return 0

cdef int write_row_fixed_mole_amount(double* out_row, int row_stride, double* out_rhs, int component_idx,
                                     int[::1] free_chemical_potential_indices, int[::1] free_stable_compset_indices,
                                     int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                                     double[::1] chemical_potentials,
                                     double[:, ::1] mass_jac, double[:, ::1] c_component,
                                     double[:, ::1] c_statevars, double[::1] c_G, double[:, ::1] masses,
                                     double[::1] phase_amt, int idx) except -1 nogil:
    cdef int free_variable_column_offset = 0
    cdef int num_statevars = c_statevars.shape[1]
    cdef int i, j, chempot_idx, compset_idx, statevar_idx
    # 2a. This component row: free chemical potentials
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        for j in range(c_component.shape[1]):
            out_row[(free_variable_column_offset + i) * row_stride] += \
                phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 2a. This component row: free stable composition sets
    for i in range(free_stable_compset_indices.shape[0]):
        compset_idx = free_stable_compset_indices[i]
        # Only fill this out if the current idx is equal to a free composition set
        if compset_idx == idx:
            out_row[(free_variable_column_offset + i) * row_stride] += masses[component_idx, 0]
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 2a. This component row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        for j in range(c_statevars.shape[0]):
            out_row[(free_variable_column_offset + i) * row_stride] += \
                phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_statevars[j, statevar_idx]
    # 3.
    for j in range(c_G.shape[0]):
        out_rhs[0] += -phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_G[j]
    # 4. Subtract fixed chemical potentials from each phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        # 6. Subtract fixed chemical potentials from the N=1 row
        for j in range(c_component.shape[1]):
            out_rhs[0] -= phase_amt[idx] * chemical_potentials[
                chempot_idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
    return 0


cdef int write_phase_row(double* equilibrium_matrix, int num_rows, double* equilibrium_rhs, int row,
                         SystemSpecification spec, SystemState state, CompsetState csst) except -1 nogil:
    write_row_stable_phase(&equilibrium_matrix[row], num_rows, &equilibrium_rhs[row], spec.free_chemical_potential_indices,
                           state.free_stable_compset_indices, spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                           state.chemical_potentials, csst.masses, csst.grad, csst.energy)
    return 0


cdef int write_component_rows(double* equilibrium_matrix, int num_rows, double* equilibrium_rhs,
                              SystemSpecification spec, SystemState state, CompsetState csst, int idx) except -1 nogil:
    cdef int component_row_offset, component_idx, system_amount_index, fixed_molefrac_cond_idx
    cdef int num_components = state.chemical_potentials.shape[0]
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    cdef double prefactor
    # 2. Contribute to the row of all fixed mole fraction conditions
    component_row_offset = num_stable_phases + num_fixed_phases
    for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
        for component_idx in range(spec.prescribed_mole_fraction_coefficients.shape[1]):
            prefactor = spec.prescribed_mole_fraction_coefficients[fixed_molefrac_cond_idx, component_idx]
            write_row_fixed_mole_fraction(&equilibrium_matrix[component_row_offset + fixed_molefrac_cond_idx], num_rows,
                                          &equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx],
                                          component_idx, spec.free_chemical_potential_indices,
                                          state.free_stable_compset_indices,
                                          spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                          state.chemical_potentials,
                                          state.mole_fractions, state.system_amount, csst.mass_jac,
                                          csst.c_component, csst.c_statevars,
                                          csst.c_G, csst.masses, csst.moles_normalization,
                                          csst.moles_normalization_grad, state.phase_amt, idx, prefactor)

    system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
    # 2X. Also handle the N=1 row
    for component_idx in range(num_components):
        write_row_fixed_mole_amount(&equilibrium_matrix[system_amount_index], num_rows,
                                    &equilibrium_rhs[system_amount_index], component_idx,
                                    spec.free_chemical_potential_indices, state.free_stable_compset_indices,
                                    spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                    state.chemical_potentials, csst.mass_jac, csst.c_component,
                                    csst.c_statevars, csst.c_G, csst.masses,
                                    state.phase_amt, idx)
    return 0


cdef int fill_equilibrium_system(double* equilibrium_matrix, int num_rows, double* equilibrium_rhs,
                                 SystemSpecification spec, SystemState state) except -1 nogil:
    """
    Fill the equilibrium matrix (Fortran order, num_rows rows) and right-hand side.
    Both must be zeroed by the caller.
    """
    cdef int stable_idx, idx, component_row_offset, fixed_idx, comp_idx
    cdef int system_amount_index, fixed_molefrac_cond_idx
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    cdef double component_residual, system_residual

    for stable_idx in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[stable_idx]
        write_phase_row(equilibrium_matrix, num_rows, equilibrium_rhs, stable_idx, spec, state,
                        <CompsetState>state._cs_state_ptrs[idx])

    # Handle phases which are fixed to be stable at some amount
    # Example shown in Eq. 60, Sundman et al 2015
    for fixed_idx in range(spec.fixed_stable_compset_indices.shape[0]):
        idx = spec.fixed_stable_compset_indices[fixed_idx]
        write_phase_row(equilibrium_matrix, num_rows, equilibrium_rhs, num_stable_phases + fixed_idx, spec, state,
                        <CompsetState>state._cs_state_ptrs[idx])

    for stable_idx in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[stable_idx]
        write_component_rows(equilibrium_matrix, num_rows, equilibrium_rhs, spec, state,
                             <CompsetState>state._cs_state_ptrs[idx], idx)

    for fixed_idx in range(spec.fixed_stable_compset_indices.shape[0]):
        idx = spec.fixed_stable_compset_indices[fixed_idx]
        write_component_rows(equilibrium_matrix, num_rows, equilibrium_rhs, spec, state,
                             <CompsetState>state._cs_state_ptrs[idx], idx)

    # Add mass residual to fixed component row RHS, plus N=1 row
    component_row_offset = num_stable_phases + num_fixed_phases
    system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
    for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
        component_residual = 0.0
        for comp_idx in range(spec.prescribed_mole_fraction_coefficients.shape[1]):
            component_residual += spec.prescribed_mole_fraction_coefficients[fixed_molefrac_cond_idx, comp_idx] * state.mole_fractions[comp_idx]
        component_residual -= spec.prescribed_mole_fraction_rhs[fixed_molefrac_cond_idx]
        equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx] -= component_residual
    system_residual = state.system_amount - spec.prescribed_system_amount
    equilibrium_rhs[system_amount_index] -= system_residual
    return 0


# Convergence criteria
cdef double ALLOWED_DELTA_Y = 5e-09
cdef double ALLOWED_DELTA_PHASE_AMT = 1e-8
cdef double ALLOWED_DELTA_STATEVAR = 1e-5  # changes defined as percent change
cdef double MASS_RESIDUAL_RTOL = 1e-6
cdef double MASS_RESIDUAL_ATOL = 1e-11
cdef double MIN_SITE_FRACTION = _MIN_SITE_FRACTION


cdef void print_convergence_criteria(SystemSpecification spec, SystemState state):
    # Recomputed with NumPy here so the converged path stays free of debugging work
    mole_fractions = np.asarray(state.mole_fractions)
    determined_indices = np.asarray(spec.determined_component_indices)
    determined_targets = np.asarray(spec.determined_component_mole_fractions)
    determined_residuals = np.abs(mole_fractions[determined_indices] - determined_targets)
    determined_passing = determined_residuals < MASS_RESIDUAL_RTOL * np.abs(determined_targets) + MASS_RESIDUAL_ATOL
    undetermined_indices = np.asarray(spec.undetermined_condition_row_indices)
    undetermined_coefficients = np.asarray(spec.prescribed_mole_fraction_coefficients)[undetermined_indices]
    undetermined_residuals = np.abs(undetermined_coefficients @ mole_fractions - np.asarray(spec.prescribed_mole_fraction_rhs)[undetermined_indices])
    undetermined_scales = np.abs(undetermined_coefficients * mole_fractions).sum(axis=1)
    undetermined_passing = undetermined_residuals < MASS_RESIDUAL_RTOL * undetermined_scales + MASS_RESIDUAL_ATOL
    print(
        f"state.largest_phase_amt_change[0]  ={state.largest_phase_amt_change[0]} (passing={state.largest_phase_amt_change[0] < ALLOWED_DELTA_PHASE_AMT})\n" \
        f"state.largest_y_change[0]          ={state.largest_y_change[0]} (passing={state.largest_y_change[0] < ALLOWED_DELTA_Y})\n" \
        f"state.largest_statevar_change[0]   ={state.largest_statevar_change[0]} (passing={state.largest_statevar_change[0] < ALLOWED_DELTA_STATEVAR})\n" \
        f"determined component residuals     ={determined_residuals} (components={determined_indices}, passing={determined_passing})\n" \
        f"undetermined condition residuals   ={undetermined_residuals} (rows={undetermined_indices}, passing={undetermined_passing})"
        )


cdef bint has_overridden_hooks(SystemSpecification spec, SystemState state):
    "Whether a subclass overrides the solver hooks, which must then be called with the GIL"
    if type(spec) is SystemSpecification and type(state) is SystemState:
        return False
    for name in ('check_convergence', 'pre_solve_hook', 'post_solve_hook'):
        if getattr(type(spec), name) is not getattr(SystemSpecification, name):
            return True
    return getattr(type(state), 'recompute') is not getattr(SystemState, 'recompute')


# SystemSpecification: decomposition of the prescribed mole fraction conditions, by coefficients
cdef dict _CONDITION_SVD_CACHE = {}

def _clear_condition_svd_cache():
    "For tests"
    _CONDITION_SVD_CACHE.clear()


cdef class SystemSpecification:
    def __init__(self, int num_statevars, int num_components, double prescribed_system_amount,
                   double[::1] initial_chemical_potentials, double[:, ::1] prescribed_mole_fraction_coefficients,
                   double[::1] prescribed_mole_fraction_rhs, int[::1] free_chemical_potential_indices,
                   int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                   int[::1] fixed_statevar_indices, int[::1] fixed_stable_compset_indices, bint debugging_output=False):
        self.num_statevars = num_statevars
        self.num_components = num_components
        self.prescribed_system_amount = prescribed_system_amount
        self.initial_chemical_potentials = initial_chemical_potentials
        self.prescribed_mole_fraction_coefficients = prescribed_mole_fraction_coefficients
        self.prescribed_mole_fraction_rhs = prescribed_mole_fraction_rhs
        self.free_chemical_potential_indices = free_chemical_potential_indices
        self.free_statevar_indices = free_statevar_indices
        self.fixed_chemical_potential_indices = fixed_chemical_potential_indices
        self.fixed_statevar_indices = fixed_statevar_indices
        self.fixed_stable_compset_indices = fixed_stable_compset_indices
        self.max_num_free_stable_phases = num_components + len(free_statevar_indices) - len(fixed_stable_compset_indices)
        self.debugging_output = debugging_output

        # The prescribed mole fraction conditions, together with the
        # normalization condition (mole fractions sum to one), may uniquely
        # determine the mole fractions of some components. Convergence of the
        # composition residuals (check_convergence) tests each determined
        # component against its unique value. Prescribed rows involving any
        # undetermined component are not covered by those tests and are
        # checked directly as row residuals.
        num_conditions = self.prescribed_mole_fraction_rhs.shape[0]
        coefficients = np.asarray(self.prescribed_mole_fraction_coefficients)
        # The decomposition depends only on the coefficients, which are the same for every point of a
        # calculation, while the right-hand side changes. Cached results are never modified.
        cache_key = (num_components, coefficients.shape, coefficients.tobytes())
        cached = _CONDITION_SVD_CACHE.get(cache_key)
        if cached is None:
            condition_matrix = np.empty((num_conditions + 1, num_components))
            condition_matrix[:num_conditions, :] = coefficients
            condition_matrix[num_conditions, :] = 1.0
            u, singular_values, vt = np.linalg.svd(condition_matrix)
            rank = int(np.sum(singular_values > max(condition_matrix.shape) * np.finfo(np.float64).eps * singular_values[0]))
            # A component is determined iff no null space direction of the conditions can change it
            determined_components = ~np.any(np.abs(vt[rank:]) > 1e-10, axis=0)
            undetermined_coefficients = coefficients[:, ~determined_components]
            cached = (u, singular_values, vt, rank, np.nonzero(determined_components)[0],
                      np.nonzero(np.any(np.abs(undetermined_coefficients) > 1e-14, axis=1))[0])
            if len(_CONDITION_SVD_CACHE) >= 256:
                _CONDITION_SVD_CACHE.clear()
            _CONDITION_SVD_CACHE[cache_key] = cached
        u, singular_values, vt, rank, determined_idx, undetermined_rows = cached
        condition_rhs = np.empty(num_conditions + 1)
        condition_rhs[:num_conditions] = self.prescribed_mole_fraction_rhs
        condition_rhs[num_conditions] = 1.0
        # Minimum-norm least-squares solution of the conditions; unique for determined components
        target_mole_fractions = vt[:rank].T @ ((u[:, :rank].T @ condition_rhs) / singular_values[:rank])
        self.determined_component_indices = np.array(determined_idx, dtype=np.int32)
        self.determined_component_mole_fractions = target_mole_fractions[determined_idx]
        self.undetermined_condition_row_indices = np.array(undetermined_rows, dtype=np.int32)

    def __getstate__(self):
        return (self.num_statevars, self.num_components, self.prescribed_system_amount,
                np.array(self.initial_chemical_potentials), np.array(self.prescribed_mole_fraction_coefficients),
                np.array(self.prescribed_mole_fraction_rhs), np.array(self.free_chemical_potential_indices),
                np.array(self.free_statevar_indices), np.array(self.fixed_chemical_potential_indices),
                np.array(self.fixed_statevar_indices), np.array(self.fixed_stable_compset_indices))
    def __setstate__(self, state):
        self.__init__(*state)

    cpdef bint check_convergence(self, SystemState state):
        return self._check_convergence(state)

    cdef int _check_convergence(self, SystemState state) except -1 nogil:
        "Returns 1 if the solution is converged, otherwise 0"
        cdef int i, comp_idx, row_idx
        cdef double target, residual, scale
        cdef bint mass_residuals_converged = True
        cdef bint solution_is_feasible
        # Determined components are checked against their unique prescribed values
        for i in range(self.determined_component_indices.shape[0]):
            comp_idx = self.determined_component_indices[i]
            target = self.determined_component_mole_fractions[i]
            mass_residuals_converged = mass_residuals_converged and (
                abs(state.mole_fractions[comp_idx] - target) < MASS_RESIDUAL_RTOL * abs(target) + MASS_RESIDUAL_ATOL)
        # Prescribed rows involving undetermined components are checked as row
        # residuals, relative to the magnitudes of the terms in the linear combination
        for i in range(self.undetermined_condition_row_indices.shape[0]):
            row_idx = self.undetermined_condition_row_indices[i]
            residual = -self.prescribed_mole_fraction_rhs[row_idx]
            scale = 0.0
            for comp_idx in range(self.num_components):
                residual += self.prescribed_mole_fraction_coefficients[row_idx, comp_idx] * state.mole_fractions[comp_idx]
                scale += abs(self.prescribed_mole_fraction_coefficients[row_idx, comp_idx] * state.mole_fractions[comp_idx])
            mass_residuals_converged = mass_residuals_converged and (
                abs(residual) < MASS_RESIDUAL_RTOL * scale + MASS_RESIDUAL_ATOL)
        if self.debugging_output:
            with gil:
                print_convergence_criteria(self, state)

        solution_is_feasible = (
            (state.largest_phase_amt_change[0] < ALLOWED_DELTA_PHASE_AMT) and
            (state.largest_y_change[0] < ALLOWED_DELTA_Y) and
            (state.largest_statevar_change[0] < ALLOWED_DELTA_STATEVAR) and
            mass_residuals_converged
        )
        if solution_is_feasible and (state.iterations_since_last_phase_change >= 10):
            return True
        else:
            return False

    cpdef bint pre_solve_hook(self, SystemState state):
        return True

    cpdef bint post_solve_hook(self, SystemState state):
        return True

    cpdef bint run_loop(self, SystemState state, int max_iterations):
        cdef bint use_overrides = has_overridden_hooks(self, state)
        cdef int converged
        if state._prepare(self):
            with nogil:
                converged = self._run_loop(state, max_iterations, use_overrides)
        else:
            # Some phase functions must not be called from several threads at once
            converged = self._run_loop(state, max_iterations, use_overrides)
        return converged

    cdef int _run_loop(self, SystemState state, int max_iterations, bint use_overrides) except -1 nogil:
        """
        Iterate the solver from state, without holding the GIL except to call hooks
        overridden in Python (use_overrides) and to print debugging output.
        Returns 1 if converged, otherwise 0.
        """
        cdef double step_size = 1.0
        cdef double target_step_size = 1.0
        cdef double step_size_initial
        cdef bint converged = False
        cdef bint phases_changed = False
        cdef bint proceed = True
        # The CompositionSet objects are only read after the loop, unless Python code runs during it
        cdef bint always_sync = use_overrides or self.debugging_output
        cdef bint synced = True
        cdef size_t iteration
        for iteration in range(max_iterations):
            if self.debugging_output:
                with gil:
                    print(f"---------------")
                    print(f"iteration {iteration+1}")
            state.iteration = iteration
            if use_overrides:
                with gil:
                    proceed = self.pre_solve_hook(state)
                    state._prepare(self)
            if not proceed:
                break
            # In the last iteration the dof may still be advanced after the recompute
            synced = always_sync or (iteration + 1 == <size_t>max_iterations)
            solve_state_nogil(self, state, use_overrides, synced)
            if use_overrides:
                with gil:
                    proceed = self.post_solve_hook(state)
                    state._prepare(self)
            if not proceed:
                break
            if state.iterations_since_last_phase_change >= 5:
                phases_changed = remove_and_consolidate_phases(self, state)
            else:
                phases_changed = False
            if use_overrides:
                with gil:
                    converged = self.check_convergence(state)
            else:
                converged = self._check_convergence(state)
            if converged:
                phases_changed = phases_changed or change_phases(self, state)
                if not phases_changed:
                    break
            state.increment_phase_metastability_counters()
            if phases_changed:
                state.iterations_since_last_phase_change = 0
            else:
                state.iterations_since_last_phase_change += 1
                # slowly ramp up step size at the beginning of solves to
                # prevent large changes from the starting point
                step_size_initial = target_step_size * (state.iteration + 1) / (20)
                step_size = min(target_step_size, step_size_initial)
                advance_state_nogil(self, state, &state._equilibrium_soln[0], step_size)
        if not synced:
            # The loop ended right after a recompute, so the dof are those it saw
            state._sync_compsets(self)
        if state.free_stable_compset_indices.shape[0] > self.max_num_free_stable_phases:
            # Gibbs phase rule violation in solution
            converged = False
        return converged

    cpdef SystemState get_new_state(self, list compsets):
        return SystemState(self, compsets)

cdef class CompsetState:
    cdef double[::1] trial_x_tmp
    cdef double energy
    cdef double[::1] grad
    cdef double[:,::1] hess
    cdef double[:,::1] masses
    cdef double[:,::1] mass_jac
    cdef double[:,::1] phase_matrix
    cdef double[:,::1] full_e_matrix
    cdef double[::1] c_G
    cdef double[:, ::1] c_statevars
    cdef double[:, ::1] c_component
    cdef double[::1] delta_y
    cdef double moles_normalization
    cdef double[::1] internal_cons
    cdef double[::1] moles_normalization_grad
    cdef int[::1] ipiv
    cdef double[:, ::1] cons_jac_tmp
    cdef double[:, ::1] phase_local_jac_tmp
    cdef double[:, ::1] mass_hess_tmp
    # Bound by SystemState._prepare
    cdef CompositionSet compset
    cdef double[::1] dof
    # Owns the memory of the arrays above (except ipiv and dof)
    cdef object _buf_owner
    # Phase amount (moles of atoms) at the last recompute, for a deferred CompositionSet update
    cdef double _last_synced_np

    def __init__(self, SystemSpecification spec, CompositionSet compset):
        cdef int n_sv = spec.num_statevars
        cdef int n_pdof = compset.phase_record.phase_dof
        cdef int n_dof = n_sv + n_pdof
        cdef int n_comp = spec.num_components
        cdef int n_ic = compset.phase_record.num_internal_cons
        cdef int n_loc = compset.num_phase_local_conditions
        cdef int n_pm = n_pdof + n_ic + n_loc
        cdef int total = (
            n_dof                    # trial_x_tmp
            + n_dof                  # grad
            + n_dof * n_dof          # hess
            + n_comp                 # masses (n_comp, 1)
            + n_comp * n_dof         # mass_jac
            + n_pm * n_pm            # phase_matrix
            + n_pm * n_pm            # full_e_matrix
            + n_pdof                 # c_G
            + n_pdof * n_sv          # c_statevars
            + n_comp * n_pdof        # c_component
            + n_ic                   # internal_cons
            + n_dof                  # moles_normalization_grad
            + n_pdof                 # delta_y
            + n_ic * n_dof           # cons_jac_tmp
            + n_loc * n_dof          # phase_local_jac_tmp
            + n_dof * n_dof          # mass_hess_tmp
        )
        # One allocation for all the work arrays, which are views into it
        cdef np.ndarray buf = np.zeros(total)
        cdef Py_ssize_t off = 0
        self._buf_owner = buf
        self.energy = 0
        self.moles_normalization = 0.0
        self.trial_x_tmp = buf[off:off + n_dof]; off += n_dof
        self.grad = buf[off:off + n_dof]; off += n_dof
        self.hess = buf[off:off + n_dof * n_dof].reshape(n_dof, n_dof); off += n_dof * n_dof
        self.masses = buf[off:off + n_comp].reshape(n_comp, 1); off += n_comp
        self.mass_jac = buf[off:off + n_comp * n_dof].reshape(n_comp, n_dof); off += n_comp * n_dof
        self.phase_matrix = buf[off:off + n_pm * n_pm].reshape(n_pm, n_pm); off += n_pm * n_pm
        self.full_e_matrix = buf[off:off + n_pm * n_pm].reshape(n_pm, n_pm); off += n_pm * n_pm
        self.c_G = buf[off:off + n_pdof]; off += n_pdof
        self.c_statevars = buf[off:off + n_pdof * n_sv].reshape(n_pdof, n_sv); off += n_pdof * n_sv
        self.c_component = buf[off:off + n_comp * n_pdof].reshape(n_comp, n_pdof); off += n_comp * n_pdof
        self.internal_cons = buf[off:off + n_ic]; off += n_ic
        self.moles_normalization_grad = buf[off:off + n_dof]; off += n_dof
        self.delta_y = buf[off:off + n_pdof]; off += n_pdof
        self.cons_jac_tmp = buf[off:off + n_ic * n_dof].reshape(n_ic, n_dof); off += n_ic * n_dof
        self.phase_local_jac_tmp = buf[off:off + n_loc * n_dof].reshape(n_loc, n_dof); off += n_loc * n_dof
        self.mass_hess_tmp = buf[off:off + n_dof * n_dof].reshape(n_dof, n_dof); off += n_dof * n_dof
        self.ipiv = np.empty(n_pm, dtype=np.int32)
        self._last_synced_np = 0.0

    def __getstate__(self):
        return (np.array(self.trial_x_tmp), self.energy, np.array(self.grad), np.array(self.hess),
                np.array(self.phase_matrix), np.array(self.full_e_matrix),
                np.array(self.masses), np.array(self.mass_jac), np.array(self.c_G), np.array(self.c_statevars),
                np.array(self.c_component), self.moles_normalization, np.array(self.internal_cons), np.array(self.moles_normalization_grad),
                np.array(self.ipiv, dtype=np.int32))
    def __setstate__(self, state):
        (self.trial_x_tmp, self.energy, self.grad, self.hess, self.phase_matrix, self.full_e_matrix,
         self.masses, self.mass_jac, self.c_G, self.c_statevars,
         self.c_component, self.moles_normalization, self.internal_cons, self.moles_normalization_grad,
         self.ipiv) = state
        self._last_synced_np = 0.0


cdef class SystemState:
    def __init__(self, SystemSpecification spec, list compsets):
        cdef CompositionSet compset
        cdef int idx, comp_idx, n_cs, n_dof_i, n_free_stable = 0
        cdef int max_num_dof = 0
        cdef double phase_comp_sum
        cdef double mass_val
        self.compsets = compsets
        n_cs = len(compsets)
        for idx in range(n_cs):
            compset = compsets[idx]
            compset.fixed = False
            n_dof_i = compset.dof.shape[0]
            if n_dof_i > max_num_dof:
                max_num_dof = n_dof_i
        for idx in range(spec.fixed_stable_compset_indices.shape[0]):
            compset = compsets[spec.fixed_stable_compset_indices[idx]]
            compset.fixed = True
        self.cs_states = [CompsetState(spec, compsets[idx]) for idx in range(n_cs)]
        self.dof = np.zeros((n_cs, max_num_dof))
        self.phase_amt = np.empty(n_cs, dtype=np.float64)
        self._free_stable_buffer = np.empty(n_cs, dtype=np.int32)
        for idx in range(n_cs):
            compset = compsets[idx]
            n_dof_i = compset.dof.shape[0]
            memcpy(&self.dof[idx, 0], &compset.dof[0], n_dof_i * sizeof(double))
            self.phase_amt[idx] = compset.NP
            if (not compset.fixed) and (compset.NP > 0.0):
                self._free_stable_buffer[n_free_stable] = idx
                n_free_stable += 1
        self.free_stable_compset_indices = self._free_stable_buffer[:n_free_stable]
        self.iteration = 0
        self.iterations_since_last_phase_change = 0
        self.metastable_phase_iterations = np.zeros(n_cs, dtype=np.int32)
        self.times_compset_removed = np.zeros(n_cs, dtype=np.int32)
        self.chemical_potentials = np.zeros(spec.num_components)
        self.previous_chemical_potentials = np.zeros(spec.num_components)
        self.largest_chemical_potential_difference = -INFINITY
        self.delta_statevars = np.zeros(spec.num_statevars)
        self.phase_compositions = np.zeros((n_cs, spec.num_components))
        self.largest_statevar_change[0] = 0
        self.largest_phase_amt_change[0] = 0
        self.largest_y_change[0] = 0
        self.system_amount = 0
        self.mole_fractions = np.zeros(spec.num_components)
        self._driving_forces = np.zeros(n_cs)
        self._phase_energies_per_mole_atoms = np.zeros((n_cs, 1))
        self._phase_amounts_per_mole_atoms = np.zeros((n_cs, spec.num_components, 1))

        for idx in range(n_cs):
            compset = compsets[idx]
            phase_comp_sum = 0.0
            for comp_idx in range(spec.num_components):
                mass_val = 0.0
                compset.phase_record.solver_formulamole_obj(&mass_val, &self.dof[idx, 0], comp_idx)
                self.phase_compositions[idx, comp_idx] = mass_val
                phase_comp_sum += mass_val
            # Convert phase fractions to formula units
            self.phase_amt[idx] /= phase_comp_sum

    def __getstate__(self):
        return (self.compsets, self.cs_states, np.asarray(self.dof), self.iteration, self.iterations_since_last_phase_change,
                self.metastable_phase_iterations, self.times_compset_removed,
                np.array(self.phase_amt), np.array(self.chemical_potentials), np.array(self.previous_chemical_potentials),
                np.array(self.phase_compositions), self.largest_chemical_potential_difference,
                self.largest_statevar_change[0], self.largest_phase_amt_change[0], self.largest_y_change[0],
                np.array(self.free_stable_compset_indices), self.system_amount, np.array(self.mole_fractions))
    def __setstate__(self, state):
        (self.compsets, self.cs_states, self.dof, self.iteration, self.iterations_since_last_phase_change,
         self.metastable_phase_iterations, self.times_compset_removed,
         self.phase_amt, self.chemical_potentials, self.previous_chemical_potentials,
         self.phase_compositions, self.largest_chemical_potential_difference, self.largest_statevar_change[0],
         self.largest_phase_amt_change[0], self.largest_y_change[0], self.free_stable_compset_indices, self.system_amount, self.mole_fractions) = state

    cdef bint _prepare(self, SystemSpecification spec) except -1:
        """
        Bind the composition sets and their states for the solver functions that run without
        the GIL, and size the work buffers for spec. Must be called again if compsets, cs_states
        or dof change.

        Returns True if the functions of all phases can be called from several threads at once.
        """
        cdef CompsetState csst
        cdef CompositionSet compset
        cdef int idx, num_free_stable, max_num_free_variables, need_lstsq_n
        cdef int max_pm = 1
        cdef bint reentrant = True
        cdef dict phase_ids = {}
        if not (len(self.compsets) == len(self.cs_states) == self.dof.shape[0]):
            raise ValueError('SystemState has inconsistent numbers of composition sets')
        self.num_compsets = len(self.compsets)
        cs_state_refs = np.empty(self.num_compsets, dtype=object)
        self._phase_ids = np.empty(self.num_compsets, dtype=np.int32)
        for idx in range(self.num_compsets):
            csst = self.cs_states[idx]
            compset = self.compsets[idx]
            csst.compset = compset
            csst.dof = self.dof[idx, :compset.dof.shape[0]]
            max_pm = max(max_pm, csst.full_e_matrix.shape[0])
            reentrant = compset.phase_record.prepare_solver_functions() and reentrant
            if compset.num_phase_local_conditions > 0:
                reentrant = reentrant and compset.phase_local_cons_jac.reentrant
            self._phase_ids[idx] = phase_ids.setdefault(compset.phase_record.phase_name, len(phase_ids))
            cs_state_refs[idx] = csst
        self._cs_state_refs = cs_state_refs
        self._cs_state_ptrs = <void**> (<np.ndarray>cs_state_refs).data

        if (not self._buffers_ready) or self._free_stable_buffer.shape[0] != self.num_compsets:
            self._free_stable_buffer = np.empty(self.num_compsets, dtype=np.int32)
            self._new_free_stable_buffer = np.empty(self.num_compsets, dtype=np.int32)
            self._remove_flags = np.empty(self.num_compsets, dtype=np.int32)
            self._add_flags = np.empty(self.num_compsets, dtype=np.int32)
        # The solver changes the stable composition sets in place, within this buffer
        num_free_stable = self.free_stable_compset_indices.shape[0]
        if num_free_stable > self.num_compsets:
            raise ValueError('SystemState has more stable composition sets than composition sets')
        for idx in range(num_free_stable):
            self._free_stable_buffer[idx] = self.free_stable_compset_indices[idx]
        self.free_stable_compset_indices = self._free_stable_buffer[:num_free_stable]

        max_num_free_variables = spec.free_chemical_potential_indices.shape[0] + self.num_compsets + \
                                 spec.free_statevar_indices.shape[0]
        if (not self._buffers_ready) or self._equilibrium_soln.shape[0] < max_num_free_variables:
            self._equilibrium_matrix = np.empty(max_num_free_variables * max_num_free_variables)
            self._equilibrium_soln = np.empty(max_num_free_variables)
        num_free_components = spec.free_chemical_potential_indices.shape[0]
        if (not self._buffers_ready) or self._ratio_test_coefs.shape[0] < max(num_free_components, self.num_compsets, 1) \
                or self._ratio_test_matrix.shape[0] < max(num_free_components * self.num_compsets, 1):
            self._ratio_test_matrix = np.empty(max(num_free_components * self.num_compsets, 1))
            self._ratio_test_coefs = np.empty(max(num_free_components, self.num_compsets, 1))
        # LAPACK workspaces, for the equilibrium system (lstsq), the ratio test (lstsq) and the phase matrices
        need_lstsq_n = max(max_num_free_variables, self.num_compsets, 1)
        if (not self._buffers_ready) or self._lstsq_s.shape[0] < need_lstsq_n:
            self._lstsq_work = np.empty(lstsq_lwork_for(need_lstsq_n))
            self._lstsq_iwork = np.empty(lstsq_liwork_for(need_lstsq_n), dtype=np.int32)
            self._lstsq_s = np.empty(need_lstsq_n)
        if (not self._buffers_ready) or self._invert_work.shape[0] < max_pm:
            self._invert_work = np.empty(max_pm)
        self._buffers_ready = True
        return reentrant

    cpdef void recompute(self, SystemSpecification spec):
        if self._prepare(spec):
            with nogil:
                self._recompute(spec, True)
        else:
            self._recompute(spec, True)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef void _sync_compsets(self, SystemSpecification spec) noexcept nogil:
        "Update every CompositionSet to the values of the last _recompute(spec, False)"
        cdef int idx
        for idx in range(self.num_compsets):
            sync_compset(<CompsetState>self._cs_state_ptrs[idx], spec.num_statevars)

    @cython.boundscheck(False)
    cdef int _recompute(self, SystemSpecification spec, bint sync_compsets) except -1 nogil:
        """
        Evaluate all composition sets at the current dof. With sync_compsets False, the CompositionSet
        objects are not updated; _sync_compsets must be called before they are used, while the dof
        are unchanged.
        """
        cdef int idx, comp_idx
        for comp_idx in range(self.mole_fractions.shape[0]):
            self.mole_fractions[comp_idx] = 0
        self.system_amount = 0
        # Compute normalized global quantities
        for idx in range(self.num_compsets):
            add_compset_amounts(self, spec, <CompsetState>self._cs_state_ptrs[idx], idx)
        for comp_idx in range(self.mole_fractions.shape[0]):
            self.mole_fractions[comp_idx] /= self.system_amount

        for idx in range(self.num_compsets):
            recompute_compset(self, spec, <CompsetState>self._cs_state_ptrs[idx], idx, sync_compsets)
        return 0

    cdef int compute_driving_forces(self) except -1 nogil:
        "Compute _driving_forces"
        cdef int idx
        # This needs to be done per mole of atoms, not per formula unit, since we compare phases to each other
        for idx in range(self.num_compsets):
            self._driving_forces[idx] = 0
            compute_driving_force(self, <CompsetState>self._cs_state_ptrs[idx], idx)
        return 0

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef void increment_phase_metastability_counters(self) noexcept nogil:
        cdef int idx, i
        cdef bint is_stable
        for idx in range(self.num_compsets):
            is_stable = False
            for i in range(self.free_stable_compset_indices.shape[0]):
                if self.free_stable_compset_indices[i] == idx:
                    is_stable = True
                    break
            if is_stable or (<CompsetState>self._cs_state_ptrs[idx]).compset.fixed:
                self.metastable_phase_iterations[idx] = 0
            else:
                self.metastable_phase_iterations[idx] += 1


@cython.boundscheck(False)
cdef void add_compset_amounts(SystemState state, SystemSpecification spec, CompsetState csst, int idx) noexcept nogil:
    cdef int comp_idx, i
    for comp_idx in range(csst.masses.shape[0]):
        for i in range(csst.masses.shape[1]):
            csst.masses[comp_idx, i] = 0
    for comp_idx in range(spec.num_components):
        csst.compset.phase_record.solver_formulamole_obj(&csst.masses[comp_idx, 0], &csst.dof[0], comp_idx)
        if state.phase_amt[idx] > 0:
            state.mole_fractions[comp_idx] += state.phase_amt[idx] * csst.masses[comp_idx, 0]
            state.system_amount += state.phase_amt[idx] * csst.masses[comp_idx, 0]
        state.phase_compositions[idx, comp_idx] = csst.masses[comp_idx, 0]


@cython.boundscheck(False)
cdef void sync_compset(CompsetState csst, int num_statevars) noexcept nogil:
    cdef double* x = &csst.dof[0]
    csst.compset.solver_update(&x[num_statevars], csst.dof.shape[0] - num_statevars, csst._last_synced_np,
                               x, num_statevars)


cdef inline void zero_1d(double[::1] a) noexcept nogil:
    if a.shape[0] > 0:
        memset(&a[0], 0, a.shape[0] * sizeof(double))


cdef inline void zero_2d(double[:, ::1] a) noexcept nogil:
    if a.shape[0] > 0 and a.shape[1] > 0:
        memset(&a[0, 0], 0, a.shape[0] * a.shape[1] * sizeof(double))


@cython.boundscheck(False)
cdef void recompute_compset(SystemState state, SystemSpecification spec, CompsetState csst, int idx,
                            bint sync_compset) noexcept nogil:
    cdef int num_components = spec.num_components
    cdef int num_statevars = spec.num_statevars
    cdef int comp_idx, statevar_idx, i, j, num_phase_dof
    cdef double phase_comp_sum
    cdef double* x = &csst.dof[0]
    # Calculate key phase quantities starting here
    phase_comp_sum = 0.0
    for comp_idx in range(num_components):
        phase_comp_sum += state.phase_compositions[idx, comp_idx]
    csst._last_synced_np = state.phase_amt[idx] * phase_comp_sum
    if sync_compset:
        csst.compset.solver_update(&x[num_statevars], csst.dof.shape[0] - num_statevars, csst._last_synced_np,
                                   x, num_statevars)
    csst.energy = 0
    zero_2d(csst.mass_jac)
    # Compute phase matrix (LHS of Eq. 41, Sundman 2015)
    zero_2d(csst.phase_matrix)
    zero_1d(csst.internal_cons)
    zero_2d(csst.hess)
    zero_1d(csst.grad)

    csst.compset.phase_record.solver_formulaobj(&csst.energy, x)
    for comp_idx in range(num_components):
        csst.compset.phase_record.solver_formulamole_grad(&csst.mass_jac[comp_idx, 0], x, comp_idx)
    csst.compset.phase_record.solver_formulahess(&csst.hess[0, 0], x)
    csst.compset.phase_record.solver_formulagrad(&csst.grad[0], x)
    csst.compset.phase_record.solver_internal_cons_func(&csst.internal_cons[0], x)

    compute_phase_matrix(csst.phase_matrix, csst.hess, csst.cons_jac_tmp, csst.phase_local_jac_tmp, csst.mass_hess_tmp, csst.compset, num_statevars, state.chemical_potentials, csst.dof)
    # Copy the phase matrix into the e matrix and invert the e matrix
    if csst.full_e_matrix.shape[0] > 0:
        memcpy(&csst.full_e_matrix[0, 0], &csst.phase_matrix[0, 0], csst.full_e_matrix.shape[0] * csst.full_e_matrix.shape[1] * sizeof(double))
    invert_matrix_buf(&csst.full_e_matrix[0,0], csst.full_e_matrix.shape[0], &csst.ipiv[0], &state._invert_work[0])

    num_phase_dof = csst.compset.phase_record.phase_dof
    zero_1d(csst.c_G)
    zero_2d(csst.c_statevars)
    zero_2d(csst.c_component)
    csst.moles_normalization = 0
    zero_1d(csst.moles_normalization_grad)
    for i in range(num_phase_dof):
        for j in range(num_phase_dof):
            csst.c_G[i] -= csst.full_e_matrix[i, j] * csst.grad[num_statevars+j]
    for i in range(num_phase_dof):
        for j in range(num_phase_dof):
            for statevar_idx in range(num_statevars):
                csst.c_statevars[i, statevar_idx] -= csst.full_e_matrix[i, j] * csst.hess[num_statevars + j, statevar_idx]
    for comp_idx in range(num_components):
        for i in range(num_phase_dof):
            for j in range(num_phase_dof):
                csst.c_component[comp_idx, i] += csst.mass_jac[comp_idx, num_statevars + j] * csst.full_e_matrix[i, j]
    for comp_idx in range(num_components):
        csst.moles_normalization += csst.masses[comp_idx, 0]
        for i in range(num_phase_dof+num_statevars):
            csst.moles_normalization_grad[i] += csst.mass_jac[comp_idx, i]


cdef int compute_driving_force(SystemState state, CompsetState csst, int idx) except -1 nogil:
    cdef int comp_idx
    for comp_idx in range(state.chemical_potentials.shape[0]):
        csst.compset.phase_record.solver_mass_obj(&state._phase_amounts_per_mole_atoms[idx, comp_idx, 0], &csst.dof[0], comp_idx)
        state._driving_forces[idx] += state.chemical_potentials[comp_idx] * state._phase_amounts_per_mole_atoms[idx, comp_idx, 0]
    csst.compset.phase_record.solver_obj(&state._phase_energies_per_mole_atoms[idx, 0], &csst.dof[0])
    state._driving_forces[idx] -= state._phase_energies_per_mole_atoms[idx, 0]
    return 0


cdef int equilibrium_system_size(SystemSpecification spec, SystemState state, int num_reserved_rows) except -1:
    cdef int num_stable_phases, num_fixed_phases, num_fixed_mole_fraction_conditions, num_free_variables

    num_stable_phases = state.free_stable_compset_indices.shape[0]
    num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    num_free_variables = spec.free_chemical_potential_indices.shape[0] + num_stable_phases + \
                         spec.free_statevar_indices.shape[0]
    if num_stable_phases + num_fixed_phases + num_fixed_mole_fraction_conditions + num_reserved_rows + 1 != num_free_variables:
        raise ValueError('Conditions do not obey Gibbs Phase Rule')
    return num_free_variables

cpdef construct_equilibrium_system(SystemSpecification spec, SystemState state, int num_reserved_rows) except *:
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_rhs
    cdef int size = equilibrium_system_size(spec, state, num_reserved_rows)
    equilibrium_matrix = np.zeros((size, size), order='F')
    equilibrium_rhs = np.zeros(size)
    state._prepare(spec)
    fill_equilibrium_system(&equilibrium_matrix[0, 0], size, &equilibrium_rhs[0], spec, state)
    return np.asarray(equilibrium_matrix), np.asarray(equilibrium_rhs)

cdef void phase_amount_differentials_to_atoms(SystemSpecification spec, SystemState state,
                                               double[::1] delta_chemical_potentials,
                                               double[::1] delta_statevars, double[::1] delta_phase_amounts):
    # The equilibrium system is solved for changes in SystemState.phase_amt (moles of formula units);
    # convert them to changes in CompositionSet.NP (moles of atoms). With M the moles of atoms per
    # formula unit, NP = phase_amt * M, so dNP = d(phase_amt) * M + phase_amt * dM.
    cdef CompsetState csst
    cdef double[::1] delta_y
    cdef double delta_moles
    cdef int idx, i
    for idx in range(len(state.compsets)):
        csst = state.cs_states[idx]
        delta_y = site_fraction_differential(csst, delta_chemical_potentials, delta_statevars)
        delta_moles = 0
        for i in range(delta_y.shape[0]):
            delta_moles += csst.moles_normalization_grad[spec.num_statevars + i] * delta_y[i]
        delta_phase_amounts[idx] = delta_phase_amounts[idx] * csst.moles_normalization + state.phase_amt[idx] * delta_moles
cpdef state_variable_differential(SystemSpecification spec, SystemState state, int target_statevar_index):
    # Sundman et al 2015, Eq. 74
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int[::1] orig_fixed_statevar_indices, orig_free_statevar_indices
    cdef int chempot_idx, statevar_idx, cs_idx, i

    orig_fixed_statevar_indices = np.array(spec.fixed_statevar_indices)
    orig_free_statevar_indices = np.array(spec.free_statevar_indices)
    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))
    spec.fixed_statevar_indices = np.setdiff1d(spec.fixed_statevar_indices, np.array(target_statevar_index))
    spec.free_statevar_indices = np.append(spec.free_statevar_indices, target_statevar_index).astype(np.int32)

    try:
        equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 1)
        equilibrium_soln[:] = 0
        # target_statevar_index is the last column of the matrix, by construction
        equilibrium_matrix[-1, -1] = 1
        equilibrium_soln[-1] = 1
        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                             state.free_stable_compset_indices.shape[0] + i]
        phase_amount_differentials_to_atoms(spec, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
        return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)
    finally:
        spec.fixed_statevar_indices = orig_fixed_statevar_indices
        spec.free_statevar_indices = orig_free_statevar_indices

cpdef fixed_component_differential(SystemSpecification spec, SystemState state, int target_component_index):
    # Based on Sundman et al 2015, Eq. 74, with some modifications
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef np.ndarray comparison_array = np.zeros(spec.prescribed_mole_fraction_coefficients.shape[1])
    comparison_array[target_component_index] = 1
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    cdef int chempot_idx, statevar_idx, cs_idx, i
    cdef bint component_was_fixed = False

    for i in range(spec.prescribed_mole_fraction_coefficients.shape[0]):
        if np.all(np.asarray(spec.prescribed_mole_fraction_coefficients[i]) == comparison_array):
            component_was_fixed = True
    if not component_was_fixed:
        raise ValueError('Target component was not fixed in the present calculation')

    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))

    equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 0)
    equilibrium_soln[:] = 0

    # delta mole fractions must sum to zero; we have degrees of freedom to decide how to distribute
    # for now, specify one dependent component
    for i in range(spec.prescribed_mole_fraction_coefficients.shape[0]):
        if np.all(np.asarray(spec.prescribed_mole_fraction_coefficients[i]) == comparison_array):
            equilibrium_soln[num_stable_phases + num_fixed_phases + i] = 1
        else:
            equilibrium_soln[num_stable_phases + num_fixed_phases + i] = 0
    lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        chempot_idx = spec.free_chemical_potential_indices[i]
        delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
    for i in range(state.free_stable_compset_indices.shape[0]):
        cs_idx = state.free_stable_compset_indices[i]
        delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
    for i in range(spec.free_statevar_indices.shape[0]):
        statevar_idx = spec.free_statevar_indices[i]
        delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                            state.free_stable_compset_indices.shape[0] + i]
    phase_amount_differentials_to_atoms(spec, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
    return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)

cpdef chemical_potential_differential(SystemSpecification spec, SystemState state, int target_component_index):
    # Sundman et al 2015, Eq. 74
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int[::1] orig_fixed_statevar_indices, orig_free_statevar_indices
    cdef int chempot_idx, statevar_idx, cs_idx, i
    cdef bint component_was_fixed = False

    for i in range(spec.fixed_chemical_potential_indices.shape[0]):
        if spec.fixed_chemical_potential_indices[i] == target_component_index:
            component_was_fixed = True
    if not component_was_fixed:
        raise ValueError('Target chemical potential was not fixed in the present calculation')

    # Release chemical potential condition
    orig_fixed_chemical_potential_indices = np.array(spec.fixed_chemical_potential_indices)
    orig_free_chemical_potential_indices = np.array(spec.free_chemical_potential_indices)
    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))
    spec.fixed_chemical_potential_indices = np.setdiff1d(spec.fixed_chemical_potential_indices, np.array(target_component_index))
    spec.free_chemical_potential_indices = np.append(spec.free_chemical_potential_indices, target_component_index).astype(np.int32)

    try:
        equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 1)
        equilibrium_soln[:] = 0
        equilibrium_matrix[-1, spec.free_chemical_potential_indices.shape[0] - 1] = 1
        equilibrium_soln[-1] = 1
        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                             state.free_stable_compset_indices.shape[0] + i]
        phase_amount_differentials_to_atoms(spec, state, delta_chemical_potentials, delta_statevars, delta_phase_amounts)
        return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)
    finally:
        spec.fixed_chemical_potential_indices = orig_fixed_chemical_potential_indices
        spec.free_chemical_potential_indices = orig_free_chemical_potential_indices

cpdef site_fraction_differential(CompsetState csst, double[::1] delta_chempots, double[::1] delta_statevars):
    # Sundman et al 2015, Eq. 78
    cdef double[::1] delta_y = np.zeros(csst.delta_y.shape[0])
    cdef int chempot_idx, statevar_idex

    for i in range(delta_y.shape[0]):
        for statevar_idx in range(delta_statevars.shape[0]):
            delta_y[i] += csst.c_statevars[i, statevar_idx] * delta_statevars[statevar_idx]
        for chempot_idx in range(delta_chempots.shape[0]):
            delta_y[i] += csst.c_component[chempot_idx, i] * delta_chempots[chempot_idx]
    return np.asarray(delta_y)

cpdef solve_state(SystemSpecification spec, SystemState state):
    cdef double[::1] equilibrium_soln
    cdef bint use_overrides = has_overridden_hooks(spec, state)
    if state._prepare(spec):
        with nogil:
            solve_state_nogil(spec, state, use_overrides, True)
    else:
        solve_state_nogil(spec, state, use_overrides, True)
    equilibrium_soln = np.array(state._equilibrium_soln[:count_free_variables(spec, state)])
    return equilibrium_soln


cdef int count_free_variables(SystemSpecification spec, SystemState state) noexcept nogil:
    return spec.free_chemical_potential_indices.shape[0] + state.free_stable_compset_indices.shape[0] + \
           spec.free_statevar_indices.shape[0]


cdef void print_phase_matrices(SystemState state):
    cdef CompsetState csst
    for i in range(state.free_stable_compset_indices.shape[0]):
        cs_idx = state.free_stable_compset_indices[i]
        csst = state.cs_states[cs_idx]
        print(state.compsets[cs_idx])
        print(f"phase matrix:\n{np.asarray(csst.phase_matrix)}")
        print(f"inv phase matrix:\n{np.asarray(csst.full_e_matrix)}")


cdef int solve_state_nogil(SystemSpecification spec, SystemState state, bint use_overrides,
                           bint sync_compsets) except -1 nogil:
    """
    Solve the equilibrium system at the current state for the step direction, into state._equilibrium_soln.
    Requires state._prepare(spec). With sync_compsets False, the CompositionSets are not updated (see _recompute).
    """
    cdef int chempot_idx, comp_idx, i
    cdef int num_rows = state.free_stable_compset_indices.shape[0] + spec.fixed_stable_compset_indices.shape[0] + \
                        spec.prescribed_mole_fraction_rhs.shape[0] + 1
    cdef int num_columns = count_free_variables(spec, state)
    cdef double* equilibrium_matrix = &state._equilibrium_matrix[0]  # Fortran ordering required by call into lapack
    cdef double* equilibrium_soln = &state._equilibrium_soln[0]

    for comp_idx in range(state.chemical_potentials.shape[0]):
        state.previous_chemical_potentials[comp_idx] = state.chemical_potentials[comp_idx]
    if use_overrides:
        with gil:
            state.recompute(spec)
            state._prepare(spec)
    else:
        state._recompute(spec, sync_compsets)

    if spec.debugging_output:
        with gil:
            print_phase_matrices(state)

    if num_rows != num_columns:
        with gil:
            raise ValueError('Conditions do not obey Gibbs Phase Rule')
    for i in range(num_rows * num_columns):
        equilibrium_matrix[i] = 0
    for i in range(num_rows):
        equilibrium_soln[i] = 0
    fill_equilibrium_system(equilibrium_matrix, num_rows, equilibrium_soln, spec, state)

    if spec.debugging_output:
        with gil:
            print(f"equilibrium matrix:\n{np.asarray(state._equilibrium_matrix[:num_rows*num_columns]).reshape((num_rows, num_columns), order='F')}")
            print(f"equilibrium rhs: {np.asarray(state._equilibrium_soln[:num_rows])}")

    lstsq_buf(equilibrium_matrix, num_rows, num_columns, equilibrium_soln, 1e-16,
              &state._lstsq_work[0], lstsq_lwork_for(num_columns), &state._lstsq_iwork[0], &state._lstsq_s[0])

    if spec.debugging_output:
        with gil:
            print(f"equilibrium solution: {np.asarray(state._equilibrium_soln[:num_rows])}")

    # set the chemical potentials from the solution
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        chempot_idx = spec.free_chemical_potential_indices[i]
        state.chemical_potentials[chempot_idx] = equilibrium_soln[i]

    # Force some chemical potentials to adopt their fixed values
    for chempot_idx in range(spec.fixed_chemical_potential_indices.shape[0]):
        comp_idx = spec.fixed_chemical_potential_indices[chempot_idx]
        state.chemical_potentials[comp_idx] = spec.initial_chemical_potentials[comp_idx]

    state.largest_chemical_potential_difference = -INFINITY
    for comp_idx in range(spec.num_components):
        state.largest_chemical_potential_difference = max(state.largest_chemical_potential_difference, abs(state.chemical_potentials[comp_idx] - state.previous_chemical_potentials[comp_idx]))
    return 0


# TODO: should we store equilibrium_soln in the state(?)
cpdef advance_state(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln, double step_size):
    cdef int num_used = count_free_variables(spec, state)
    if num_used > spec.free_chemical_potential_indices.shape[0] and equilibrium_soln.shape[0] < num_used:
        raise IndexError('Out of bounds on buffer access (axis 0)')
    cdef double* soln = &equilibrium_soln[0] if equilibrium_soln.shape[0] > 0 else NULL
    if state._prepare(spec):
        with nogil:
            advance_state_nogil(spec, state, soln, step_size)
    else:
        advance_state_nogil(spec, state, soln, step_size)


cdef int advance_state_nogil(SystemSpecification spec, SystemState state, double* equilibrium_soln, double step_size) except -1 nogil:
    "Requires state._prepare(spec)."
    # Apply linear corrections in phase amounts, state variables and site fractions
    cdef double psc, phase_amt_step_size, x0
    cdef int i, idx, compset_idx, statevar_idx
    cdef int soln_index_offset = spec.free_chemical_potential_indices.shape[0]  # Chemical potentials handled after solving

    cdef double MIN_PHASE_AMOUNT = 1e-16

    # 1. Step in phase amounts
    # Determine largest allowable step size such that the smallest phase amount is zero
    phase_amt_step_size = step_size
    for i in range(state.free_stable_compset_indices.shape[0]):
        compset_idx = state.free_stable_compset_indices[i]
        if state.phase_amt[compset_idx] + equilibrium_soln[soln_index_offset + i] < MIN_PHASE_AMOUNT:
            # Assuming:
            # 1. NP>0 (the phase would not be a free_stable_compset if not) and
            # 2. delta_NP<0 (must be true if assumption #1 is true and this condition is true)
            # The largest allowable step size satisfies the equation: (NP + step_size * delta_NP = MIN_PHASE_AMOUNT)
            if abs(equilibrium_soln[soln_index_offset + i]) > MIN_PHASE_AMOUNT:
                phase_amt_step_size = min(phase_amt_step_size, (MIN_PHASE_AMOUNT - state.phase_amt[compset_idx]) / equilibrium_soln[soln_index_offset + i])
    # enforce a non-negative step size in case floating point precision near
    # MIN_PHASE_AMOUNT causes phase_amt_step_size to be a negative step
    phase_amt_step_size = max(phase_amt_step_size, 0.0)
    # Update the phase amounts using the largest allowable step size
    state.largest_phase_amt_change[0] = 0
    for i in range(state.free_stable_compset_indices.shape[0]):
        compset_idx = state.free_stable_compset_indices[i]
        state.phase_amt[compset_idx] += phase_amt_step_size * equilibrium_soln[soln_index_offset + i]
        if state.phase_amt[compset_idx] < MIN_PHASE_AMOUNT:
            # force non-zero, positive amounts to avoid divide by zero
            state.phase_amt[compset_idx] = MIN_PHASE_AMOUNT
        state.largest_phase_amt_change[0] = max(state.largest_phase_amt_change[0], abs(phase_amt_step_size * equilibrium_soln[soln_index_offset + i]))
    soln_index_offset += state.free_stable_compset_indices.shape[0]

    # 2. Step in state variables
    state.largest_statevar_change[0] = 0
    for statevar_idx in range(state.delta_statevars.shape[0]):
        state.delta_statevars[statevar_idx] = 0
    for i in range(spec.free_statevar_indices.shape[0]):
        statevar_idx = spec.free_statevar_indices[i]
        state.delta_statevars[statevar_idx] = equilibrium_soln[soln_index_offset + i]
        x0 = (<CompsetState>state._cs_state_ptrs[0]).dof[statevar_idx]
        if x0 == 0:
            psc = INFINITY
        else:
            psc = abs(state.delta_statevars[statevar_idx] / x0)
        state.largest_statevar_change[0] = max(state.largest_statevar_change[0], psc)
    # Update state variables in the `x` array
    for idx in range(state.num_compsets):
        for statevar_idx in range(state.delta_statevars.shape[0]):
            (<CompsetState>state._cs_state_ptrs[idx]).dof[statevar_idx] += state.delta_statevars[statevar_idx]
        # We need real state variable bounds support

    # 3. Step in phase internal degrees of freedom
    state.largest_y_change[0] = 0.0
    for idx in range(state.num_compsets):
        step_size = advance_compset(spec, state, <CompsetState>state._cs_state_ptrs[idx], idx, step_size)
    return 0


cdef double advance_compset(SystemSpecification spec, SystemState state, CompsetState csst, int idx, double step_size) except? -1 nogil:
    "Step the internal degrees of freedom of one composition set. Returns the step size, which may be reduced."
    cdef bint exceeded_bounds
    cdef double minimum_step_size
    cdef int i, cons_idx, statevar_idx, chempot_idx
    cdef double* x = &csst.dof[0]
    cdef double* new_y = &csst.trial_x_tmp[0]
    cdef int num_dof = csst.dof.shape[0]

    # Construct delta_y from Eq. 43 in Sundman 2015
    for i in range(csst.delta_y.shape[0]):
        csst.delta_y[i] = 0

    for i in range(csst.delta_y.shape[0]):
        csst.delta_y[i] += csst.c_G[i]
        for statevar_idx in range(state.delta_statevars.shape[0]):
            csst.delta_y[i] += csst.c_statevars[i, statevar_idx] * state.delta_statevars[statevar_idx]
        for chempot_idx in range(state.chemical_potentials.shape[0]):
            csst.delta_y[i] += csst.c_component[chempot_idx, i] * state.chemical_potentials[chempot_idx]
        for cons_idx in range(csst.internal_cons.shape[0]):
            csst.delta_y[i] -= csst.full_e_matrix[csst.delta_y.shape[0] + cons_idx, i] * csst.internal_cons[cons_idx]

    for i in range(num_dof):
        new_y[i] = x[i]
    minimum_step_size = 1e-20 * step_size
    while step_size >= minimum_step_size:
        exceeded_bounds = False
        for i in range(spec.num_statevars, num_dof):
            new_y[i] = x[i] + step_size * csst.delta_y[i - spec.num_statevars]
            if new_y[i] > 1:
                if (new_y[i] - 1) > 1e-11:
                    # Allow some tolerance in the name of progress
                    exceeded_bounds = True
                new_y[i] = 1
            elif new_y[i] < MIN_SITE_FRACTION:
                if (MIN_SITE_FRACTION - new_y[i]) > 1e-11:
                    # Allow some tolerance in the name of progress
                    exceeded_bounds = True
                # Reduce by two orders of magnitude, or MIN_SITE_FRACTION, whichever is larger
                new_y[i] = max(x[i]/100, MIN_SITE_FRACTION)
        if exceeded_bounds:
            step_size *= 0.5
            continue
        break
    # Only allow stable or fixed phases can contribute to state.largest_y_change
    if (state.phase_amt[idx] > 0) or csst.compset.fixed:
        for i in range(spec.num_statevars, num_dof):
            state.largest_y_change[0] = max(state.largest_y_change[0], abs(x[i] - new_y[i]))
    for i in range(num_dof):
        x[i] = new_y[i]
    return step_size


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint is_fixed_stable(SystemSpecification spec, int idx) noexcept nogil:
    cdef int i
    for i in range(spec.fixed_stable_compset_indices.shape[0]):
        if spec.fixed_stable_compset_indices[i] == idx:
            return True
    return False


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint remove_and_consolidate_phases(SystemSpecification spec, SystemState state) noexcept nogil:
    """Remove phases that have become unstable (phase amount <= 0) and consolidate composition sets in an artificial misicbility gap.

    Updates the state in place.
    """
    cdef int i, j, idx, idx2, cp_idx, comp_idx, phase_idx, num_kept
    cdef int num_to_remove = 0
    cdef int num_free_stable = state.free_stable_compset_indices.shape[0]
    cdef int[::1] to_remove = state._remove_flags
    cdef bint phases_changed = False
    cdef bint compsets_should_be_consolidated
    cdef double composition_difference
    cdef double COMPSET_CONSOLIDATE_DISTANCE = 1e-4

    for idx in range(state.num_compsets):
        to_remove[idx] = False
    for i in range(num_free_stable):
        idx = state.free_stable_compset_indices[i]
        if (<CompsetState>state._cs_state_ptrs[idx]).compset.fixed:
            continue
        if to_remove[idx]:
            continue
        # Remove unstable phases
        if state.phase_amt[idx] < 1e-10:
            to_remove[idx] = True
            num_to_remove += 1
            state.phase_amt[idx] = 0
            continue
        for j in range(num_free_stable):
            idx2 = state.free_stable_compset_indices[j]
            if idx == idx2:
                continue
            if (<CompsetState>state._cs_state_ptrs[idx2]).compset.fixed:
                continue
            if state._phase_ids[idx] != state._phase_ids[idx2]:
                continue
            if to_remove[idx2]:
                continue
            # Detect if these compsets describe the same internal configuration inside a miscibility gap
            compsets_should_be_consolidated = True
            # Detected based on composition, we may miss gaps that have nearly
            # the same composition, but different site fractions (such as ordering)
            for comp_idx in range(spec.num_components):
                composition_difference = abs(state.phase_compositions[idx, comp_idx] - state.phase_compositions[idx2, comp_idx])
                if composition_difference > COMPSET_CONSOLIDATE_DISTANCE:
                    compsets_should_be_consolidated = False
                    break
            if compsets_should_be_consolidated:
                to_remove[idx2] = True
                num_to_remove += 1
                if not is_fixed_stable(spec, idx):
                    # ensure that the consolidated phase is stable
                    state.phase_amt[idx] = max(state.phase_amt[idx] + state.phase_amt[idx2], 1e-8)
                state.phase_amt[idx2] = 0
    if num_to_remove > 0:
        if num_to_remove - num_free_stable == 0:
            # Do not allow all phases to leave the system
            for i in range(num_free_stable):
                phase_idx = state.free_stable_compset_indices[i]
                state.phase_amt[phase_idx] = 1
            for comp_idx in range(state.chemical_potentials.shape[0]):
                state.chemical_potentials[comp_idx] = 0
            # Force some chemical potentials to adopt their fixed values
            for cp_idx in range(spec.fixed_chemical_potential_indices.shape[0]):
                comp_idx = spec.fixed_chemical_potential_indices[cp_idx]
                state.chemical_potentials[comp_idx] = spec.initial_chemical_potentials[comp_idx]
        else:
            # Keep the remaining indices in (sorted) order, in place
            num_kept = 0
            for i in range(num_free_stable):
                idx = state.free_stable_compset_indices[i]
                if to_remove[idx]:
                    state.times_compset_removed[idx] += 1
                else:
                    state._free_stable_buffer[num_kept] = idx
                    num_kept += 1
            state.free_stable_compset_indices = state._free_stable_buffer[:num_kept]
            phases_changed = True
    return phases_changed

@cython.boundscheck(False)
@cython.wraparound(False)
cdef int ratio_test(SystemSpecification spec, SystemState state, int entering_cs_idx, int[::1] stable_cs_indices) noexcept nogil:
    "Return the index of the stable composition set to replace with the entering composition set by the simplex ratio test."
    cdef int num_free_components = spec.free_chemical_potential_indices.shape[0]
    cdef int num_stable = stable_cs_indices.shape[0]
    cdef int num_coefs = max(num_free_components, num_stable)
    # (column-major num_free_components x num_stable, in buffers allocated by _prepare)
    cdef double *stable_compositions = &state._ratio_test_matrix[0]
    cdef double *coefs = &state._ratio_test_coefs[0]
    cdef int i, j, comp_idx
    cdef int leaving_cs_idx = stable_cs_indices[0]
    cdef double smallest_ratio = INFINITY
    for i in range(num_coefs):
        coefs[i] = 0
    for i in range(num_free_components):
        comp_idx = spec.free_chemical_potential_indices[i]
        coefs[i] = state.phase_compositions[entering_cs_idx, comp_idx]
        for j in range(num_stable):
            stable_compositions[i + j * num_free_components] = state.phase_compositions[stable_cs_indices[j], comp_idx]
    lstsq_buf(stable_compositions, num_free_components, num_stable, coefs, num_coefs * DBL_EPSILON,
              &state._lstsq_work[0], lstsq_lwork_for(num_stable), &state._lstsq_iwork[0], &state._lstsq_s[0])
    for j in range(num_stable):
        if coefs[j] > 0 and state.phase_amt[stable_cs_indices[j]] / coefs[j] < smallest_ratio:
            smallest_ratio = state.phase_amt[stable_cs_indices[j]] / coefs[j]
            leaving_cs_idx = stable_cs_indices[j]
    return leaving_cs_idx


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int change_phases(SystemSpecification spec, SystemState state) except -1 nogil:
    "Returns 1 if the stable composition sets changed, otherwise 0."
    cdef int idx, i, cs_idx, leaving_cs_idx, smallest_df_cs_idx, num_new_free_stable, num_possible
    cdef int num_free_stable = state.free_stable_compset_indices.shape[0]
    cdef int num_to_remove = 0
    cdef int num_to_add = 0
    cdef int max_allowed_to_add
    cdef bint phases_changed, is_new_free_stable, should_add_compset
    cdef int[::1] to_remove = state._remove_flags
    cdef int[::1] to_add = state._add_flags
    cdef double[::1] driving_forces = state._driving_forces
    cdef double MIN_PHASE_AMOUNT = 1e-9
    cdef int MIN_REQUIRED_METASTABLE_PHASE_ITERATIONS_TO_ADD = 5
    cdef double MIN_DRIVING_FORCE_TO_ADD = 1e-5
    cdef int MAX_ALLOWED_TIMES_COMPSET_REMOVED = 4
    state.compute_driving_forces()
    if num_free_stable > spec.max_num_free_stable_phases:
        # Gibbs phase rule is currently being violated
        # Try forcing phases with small amounts out of the equilibrium
        MIN_PHASE_AMOUNT = 1e-4
    for cs_idx in range(state.num_compsets):
        to_remove[cs_idx] = False
        to_add[cs_idx] = False
    for i in range(num_free_stable):
        cs_idx = state.free_stable_compset_indices[i]
        if state.phase_amt[cs_idx] < MIN_PHASE_AMOUNT:
            to_remove[cs_idx] = True
            num_to_remove += 1

    # Only add phases with positive driving force which have been metastable for at least 5 iterations, which have been removed fewer than 4 times
    for cs_idx in range(state.metastable_phase_iterations.shape[0]):
        should_add_compset = (
            (state.metastable_phase_iterations[cs_idx] >= MIN_REQUIRED_METASTABLE_PHASE_ITERATIONS_TO_ADD)
            and (driving_forces[cs_idx] > MIN_DRIVING_FORCE_TO_ADD)
            and (state.times_compset_removed[cs_idx] < MAX_ALLOWED_TIMES_COMPSET_REMOVED)
        )
        if should_add_compset:
            to_add[cs_idx] = True
    # Finally, remove all currently stable compsets as candidates
    for i in range(num_free_stable):
        to_add[state.free_stable_compset_indices[i]] = False
    for cs_idx in range(state.num_compsets):
        num_to_add += to_add[cs_idx]
    max_allowed_to_add = spec.max_num_free_stable_phases + num_to_remove - num_free_stable
    # We must obey the Gibbs phase rule
    if num_to_add > 0:
        # Add the compset with least amount (but still positive) driving force
        smallest_df_cs_idx = -1
        for cs_idx in range(state.num_compsets):
            if not to_add[cs_idx]:
                continue
            if (smallest_df_cs_idx == -1) or (driving_forces[cs_idx] < driving_forces[smallest_df_cs_idx]):
                smallest_df_cs_idx = cs_idx
            to_add[cs_idx] = False
        to_add[smallest_df_cs_idx] = True
        if max_allowed_to_add < 1:
            # We are at the maximum number of allowed phases, yet there is still positive driving force
            num_possible = 0
            for i in range(num_free_stable):
                cs_idx = state.free_stable_compset_indices[i]
                if not to_remove[cs_idx]:
                    state._new_free_stable_buffer[num_possible] = cs_idx
                    num_possible += 1
            if num_possible == 0:
                with gil:
                    raise IndexError('No stable composition set can be destabilized')
            leaving_cs_idx = ratio_test(spec, state, smallest_df_cs_idx, state._new_free_stable_buffer[:num_possible])
            to_remove[leaving_cs_idx] = True
            num_to_remove += 1
            state.phase_amt[leaving_cs_idx] = 0
    # New stable compsets: the current ones which are not removed, and the added one, in sorted order
    num_new_free_stable = 0
    for cs_idx in range(state.num_compsets):
        is_new_free_stable = to_add[cs_idx]
        for i in range(num_free_stable):
            if state.free_stable_compset_indices[i] == cs_idx:
                is_new_free_stable = not to_remove[cs_idx]
                break
        if is_new_free_stable:
            state._new_free_stable_buffer[num_new_free_stable] = cs_idx
            num_new_free_stable += 1
    for i in range(num_free_stable):
        cs_idx = state.free_stable_compset_indices[i]
        if to_remove[cs_idx]:
            state.times_compset_removed[cs_idx] += 1
    for idx in range(state.num_compsets):
        if to_add[idx] or (not to_remove[idx] and is_free_stable(state, idx)):
            # Force some amount of newly stable phases
            if state.phase_amt[idx] < 1e-10:
                state.phase_amt[idx] = 1e-10
        # Force unstable phase amounts to zero
        else:
            state.phase_amt[idx] = 0
    # feasible system, and no phases to add or remove, if the sets are equal
    phases_changed = (num_to_remove > 0) or (num_to_add > 0)
    for i in range(num_new_free_stable):
        state._free_stable_buffer[i] = state._new_free_stable_buffer[i]
    state.free_stable_compset_indices = state._free_stable_buffer[:num_new_free_stable]
    return phases_changed


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint is_free_stable(SystemState state, int idx) noexcept nogil:
    cdef int i
    for i in range(state.free_stable_compset_indices.shape[0]):
        if state.free_stable_compset_indices[i] == idx:
            return True
    return False
