# distutils: language = c++
from collections import OrderedDict
import numpy as np
cimport numpy as np
cimport cython
from pycalphad.core.solver import Solver
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.phase_rec cimport PhaseRecord
from pycalphad.core.constants import *


cpdef bint add_new_phases(object composition_sets, object phase_records,
                          object grid, object current_idx, np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials,
                          double[::1] state_variables, double minimum_df, bint verbose) except *:
    """
    Attempt to add a new phase with the largest driving force (based on chemical potentials). Candidate phases
    are taken from current_grid and modify the composition_sets object. The function returns a boolean indicating
    whether it modified composition_sets.
    """
    cdef double[:] driving_forces
    cdef int comp_idx
    cdef int df_idx = 0
    cdef double largest_df = -np.inf
    cdef double[:] df_comp
    cdef double[:,::1] current_grid_Y = grid.Y[*current_idx, ...]
    cdef double[:,::1] current_grid_X = grid.X[*current_idx, ...]
    cdef np.ndarray current_grid_Phase = grid.Phase[*current_idx, ...]
    cdef unicode df_phase_name
    cdef CompositionSet compset
    cdef bint distinct = False
    driving_forces = np.dot(current_grid_X, chemical_potentials) - grid.GM[*current_idx, ...]
    for i in range(driving_forces.shape[0]):
        if driving_forces[i] > largest_df:
            largest_df = driving_forces[i]
            df_idx = i
    if largest_df > minimum_df:
        # To add a phase, must not be within COMP_DIFFERENCE_TOL of composition of the same phase of its type
        df_comp = current_grid_X[df_idx]
        df_phase_name = <unicode>current_grid_Phase[df_idx]
        if df_phase_name == '_FAKE_':
            if verbose:
                print('Chemical potentials are poorly conditioned')
            return False
        for compset in composition_sets:
            if compset.phase_record.phase_name != df_phase_name:
                continue
            distinct = False
            for comp_idx in range(df_comp.shape[0]):
                if abs(df_comp[comp_idx] - compset.X[comp_idx]) > COMP_DIFFERENCE_TOL:
                    distinct = True
            if not distinct:
                if verbose:
                    print('Candidate composition set ' + df_phase_name + ' at ' + str(np.array(df_comp)) + ' is not distinct')
                return False
        compset = CompositionSet(phase_records[df_phase_name])
        compset.update(current_grid_Y[df_idx, :compset.phase_record.phase_dof], 1e-6,
                       state_variables)
        composition_sets.append(compset)
        if verbose:
            print('Adding ' + repr(compset) + ' Driving force: ' + str(largest_df))
        return True
    return False

@cython.boundscheck(False)
cdef int argmax(double* a, int a_shape) nogil:
    cdef int i
    cdef int result = 0
    cdef double highest = -1e30
    for i in range(a_shape):
        if a[i] > highest:
            highest = a[i]
            result = i
    return result

def add_nearly_stable(object composition_sets, object phase_records,
                      object grid, object current_idx, np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials,
                      double[::1] state_variables, double minimum_df, bint verbose):
    cdef double[::1] driving_forces, driving_forces_for_phase
    cdef double[:,::1] current_grid_Y = grid.Y[*current_idx, ...]
    cdef double[:,::1] current_grid_X = grid.X[*current_idx, ...]
    cdef double[::1] current_grid_GM = grid.GM[*current_idx, ...]
    cdef unicode phase_name
    cdef CompositionSet compset = composition_sets[0]
    cdef set entered_phases = {compset.phase_record.phase_name for compset in composition_sets}
    cdef PhaseRecord phase_record
    cdef int df_idx, minimum_df_idx
    cdef bint phases_added = False
    driving_forces = np.dot(current_grid_X, chemical_potentials) - current_grid_GM
    # Add unrepresented phases as metastable composition sets
    # This should help catch phases around the limit of stability
    for phase_name in sorted(phase_records.keys()):
        if phase_name in entered_phases:
            continue
        phase_record = phase_records[phase_name]
        phase_indices = grid.attrs['phase_indices'].get(phase_name, slice(0,0))
        if phase_indices.start == phase_indices.stop:
            # Phase has zero feasible grid points to consider
            continue
        driving_forces_for_phase = driving_forces[phase_indices.start:phase_indices.stop]
        minimum_df_idx = argmax(&driving_forces_for_phase[0], driving_forces_for_phase.shape[0])
        if driving_forces_for_phase[minimum_df_idx] >= minimum_df:
            phases_added = True
            df_idx = phase_indices.start + minimum_df_idx
            compset = CompositionSet(phase_record)
            compset.update(current_grid_Y[df_idx, :phase_record.phase_dof], 0.0, state_variables)
            if verbose:
                print('Adding metastable ' + repr(compset) + ' Driving force: ' + str(driving_forces_for_phase[minimum_df_idx]))
            composition_sets.append(compset)
    return phases_added


_POINTS_PER_BATCH = 8


class _EquilibriumContext:
    "Lookups for _solve_eq_at_point that are the same for every point of a calculation"
    def __init__(self, properties, phase_records, grid, conds_keys, state_variables, verbose, iter_solver):
        self.phase_records = phase_records
        self.grid = grid
        self.conds_keys = conds_keys
        self.verbose = verbose
        self.iter_solver = iter_solver
        # Factored out via profiling
        self.prop_MU_values = properties.MU
        self.prop_NP_values = properties.NP
        self.prop_Phase_values = properties.Phase
        self.prop_X_values = properties.X
        self.prop_Y_values = properties.Y
        self.prop_GM_values = properties.GM
        str_state_variables = [str(k) for k in state_variables if str(k) in grid.coords.keys()]
        self.conds_coords = [properties.coords[str(b)] for b in conds_keys]
        self.local_positions = [i for i, key in enumerate(conds_keys) if getattr(key, 'phase_name', None) is not None]
        self.sv_positions = [i for i, key in enumerate(conds_keys) if (str(key) in str_state_variables)]
        self.sv_condition_keys = [state_variables[str_state_variables.index(key)] for key in str_state_variables]
        self.x_condition_keys = [key for key in conds_keys if str(key).startswith('X_')]
        # Free state variables (P, T, etc.) listed in the results
        # The LightDataset interface is not clear here
        self.free_sv_outputs = [(sv_idx, properties.data_vars[ssv][1]) for sv_idx, ssv in enumerate(str_state_variables)
                                if properties.data_vars.get(ssv, None) is not None]


def _solve_eq_at_points(context, point_indices):
    for multi_index in point_indices:
        _solve_eq_at_point(context, multi_index)


def _solve_eq_at_point(context, tuple multi_index):
    "Compute the equilibrium at one point (multi_index) of the conditions, into the result arrays"
    cdef double indep_sum
    cdef int phase_idx
    cdef bint converged, changed_phases
    cdef PhaseRecord phase_record
    cdef CompositionSet compset
    cdef np.ndarray[ndim=1, dtype=np.float64_t] chemical_potentials
    phase_records = context.phase_records
    grid = context.grid
    conds_keys = context.conds_keys
    verbose = context.verbose
    iter_solver = context.iter_solver
    prop_GM_values = context.prop_GM_values
    local_positions = context.local_positions
    sv_positions = context.sv_positions
    sv_condition_keys = context.sv_condition_keys
    x_condition_keys = context.x_condition_keys
    free_sv_outputs = context.free_sv_outputs
    # A lot of this code relies on cur_conds being ordered!
    converged = False
    changed_phases = False
    cur_conds = OrderedDict(zip(conds_keys,
                                [np.asarray(coords[a], dtype=np.float64)
                                 for a, coords in zip(multi_index, context.conds_coords)]))
    # assume 'points' and other dimensions (internal dof, etc.) always follow
    curr_idx = [multi_index[i] for i in local_positions] + [multi_index[i] for i in sv_positions]
    state_variable_values = np.array([cur_conds[key] for key in sv_condition_keys])
    # Views of this point's results
    point_MU = context.prop_MU_values[multi_index]
    point_NP = context.prop_NP_values[multi_index]
    point_Phase = context.prop_Phase_values[multi_index]
    point_X = context.prop_X_values[multi_index]
    point_Y = context.prop_Y_values[multi_index]
    # sum of independently specified components
    indep_sum = np.sum([float(cur_conds[key]) for key in x_condition_keys])
    if indep_sum > 1:
        # Sum of independent component mole fractions greater than one
        # Skip this condition set
        # We silently allow this to make 2-D composition mapping easier
        point_MU[...] = np.nan
        point_NP[:] = np.nan
        point_Phase[:] = ''
        point_X[:] = np.nan
        point_Y[...] = np.nan
        prop_GM_values[multi_index] = np.nan
        return

    composition_sets = []
    for phase_idx, phase_name in enumerate(point_Phase):
        if phase_name == '' or phase_name == '_FAKE_':
            continue
        phase_record = phase_records[phase_name]
        sfx = point_Y[phase_idx, :phase_record.phase_dof]
        phase_amt = point_NP[phase_idx]
        phase_amt = max(phase_amt, MIN_PHASE_FRACTION)
        compset = CompositionSet(phase_record)
        compset.update(sfx, phase_amt, state_variable_values)
        composition_sets.append(compset)
    chemical_potentials = point_MU
    add_nearly_stable(composition_sets, phase_records, grid, curr_idx, chemical_potentials,
                      state_variable_values, -1000, verbose)
    phase_amt_sum = 0.0
    for compset in composition_sets:
        phase_amt_sum += compset.NP
    for compset in composition_sets:
        compset.NP /= phase_amt_sum
    iterations = 0
    while (iterations < 10) and (not iter_solver.ignore_convergence):
        if len(composition_sets) == 0:
            changed_phases = False
            break
        result = iter_solver.solve(composition_sets, cur_conds)

        chemical_potentials[:] = result.chemical_potentials
        changed_phases = add_new_phases(composition_sets, phase_records,
                                        grid, curr_idx, chemical_potentials, state_variable_values,
                                        1e-4, verbose)
        iterations += 1
        if not changed_phases:
            break
    if changed_phases:
        result = iter_solver.solve(composition_sets, cur_conds)
        chemical_potentials[:] = result.chemical_potentials
    if not iter_solver.ignore_convergence:
        converged = result.converged
    else:
        converged = True
    if converged:
        if verbose:
            print('Composition Sets', composition_sets)
        point_MU[...] = chemical_potentials
        point_Phase[:] = ''
        point_NP[:len(composition_sets)] = [compset.NP for compset in composition_sets]
        point_NP[len(composition_sets):] = np.nan
        point_Y[...] = np.nan
        point_X[:] = 0
        prop_GM_values[multi_index] = 0
        # Copy out any free state variables (P, T, etc.)
        # All CompositionSets should have equal state variable values, so we copy from the first one
        for sv_idx, sv_values in free_sv_outputs:
            sv_values[multi_index] = composition_sets[0].dof[sv_idx]
        for phase_idx in range(len(composition_sets)):
            point_Phase[phase_idx] = composition_sets[phase_idx].phase_record.phase_name
        for phase_idx in range(len(composition_sets), point_Phase.shape[-1]):
            point_Phase[phase_idx] = ''
            point_X[phase_idx, :] = np.nan
        for phase_idx in range(len(composition_sets)):
            compset = composition_sets[phase_idx]
            point_Y[phase_idx, :compset.phase_record.phase_dof] = \
                compset.dof[len(compset.phase_record.state_variables):]
            point_X[phase_idx, :] = compset.X
            prop_GM_values[multi_index] += compset.NP * compset.energy
    else:
        point_MU[...] = np.nan
        point_NP[...] = np.nan
        point_X[...] = np.nan
        point_Y[...] = np.nan
        prop_GM_values[multi_index] = np.nan
        point_Phase[...] = ''


def _solve_eq_at_conditions(properties, phase_records, grid, conds_keys, state_variables, verbose, solver=None):
    """
    Compute equilibrium for the given conditions.
    This private function is meant to be called from a worker subprocess.
    For that case, usually only a small slice of the master 'properties' is provided.
    Since that slice will be copied, we also return the modified 'properties'.

    Parameters
    ----------
    properties : Dataset
        Will be modified! Thermodynamic properties and conditions.
    phase_records : dict of PhaseRecord
        Details on phase callables.
    grid : Dataset
        Sample of energy landscape of the system.
    conds_keys : List[v.StateVariable]
        List of conditions sorted in dimension order.
    state_variables : List[v.StateVariable]
        List of state variables sorted in dimension order.
    verbose : bool
        Print details.
    solver : pycalphad.core.solver.SolverBase
        Instance of a SolverBase subclass. If None is supplied, defaults to a Solver.

    Returns
    -------
    properties : Dataset
        Modified with equilibrium values.
    """
    iter_solver = solver if solver is not None else Solver(verbose=verbose, remove_metastable=True)
    context = _EquilibriumContext(properties, phase_records, grid, conds_keys, state_variables, verbose, iter_solver)
    try:
        num_threads = int(iter_solver.options.get('num_threads', 1) or 1)
    except AttributeError:
        num_threads = 1
    it = np.nditer(properties.GM, flags=['multi_index'])
    if num_threads <= 1 or verbose:
        while not it.finished:
            _solve_eq_at_point(context, it.multi_index)
            it.iternext()
    else:
        # Opt-in (Solver(num_threads=...)): the points are independent and the minimizer runs without the
        # GIL, so points are solved concurrently. Every point does the same computation as in the loop above.
        point_indices = []
        while not it.finished:
            point_indices.append(it.multi_index)
            it.iternext()
        batches = [point_indices[start:start + _POINTS_PER_BATCH]
                   for start in range(0, len(point_indices), _POINTS_PER_BATCH)]
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            for _ in executor.map(partial(_solve_eq_at_points, context), batches):
                pass
    return properties
