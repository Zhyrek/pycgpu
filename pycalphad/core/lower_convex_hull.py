"""
The lower_convex_hull module handles geometric calculations associated with
equilibrium calculation.
"""
from pycalphad.property_framework.computed_property import LinearCombination
from .hyperplane import HullGridIndex
from pycalphad.variables import ChemicalPotential, MassFraction, MoleFraction, IndependentPotential, SiteFraction, SystemMolesType
import numpy as np


def lower_convex_hull(global_grid, state_variables, conds_keys, phase_record_factory, result_array):
    """
    Find the simplices on the lower convex hull satisfying the specified
    conditions in the result array.

    Parameters
    ----------
    global_grid : Dataset
        A sample of the energy surface of the system.
    state_variables : List[v.StateVariable]
        A list of the state variables (e.g., P, T) used in this calculation.
    conds_keys : List
        A list of the keys of the conditions used in this calculation.
    phase_record_factory : PhaseRecordFactory
        PhaseRecordFactory object corresponding to this calculation.
    result_array : Dataset
        This object will be modified!
        Coordinates correspond to conditions axes.

    Returns
    -------
    None. Results are written to result_array.

    Notes
    -----
    This routine will not check if any simplex is degenerate.
    Degenerate simplices will manifest with duplicate or NaN indices.

    Examples
    --------
    None yet.
    """
    state_variables = sorted(state_variables, key=str)
    local_conds_keys = [c for c in conds_keys if getattr(c, 'phase_name', None) is not None]
    str_conds_keys = [str(c) for c in conds_keys]

    # factored out via profiling
    result_array_GM_values = result_array.GM
    result_array_points_values = result_array.points
    result_array_MU_values = result_array.MU
    result_array_NP_values = result_array.NP
    result_array_X_values = result_array.X
    result_array_Y_values = result_array.Y
    result_array_Phase_values = result_array.Phase
    global_grid_GM_values = global_grid.GM
    global_grid_X_values = global_grid.X
    global_grid_Y_values = global_grid.Y
    global_grid_Phase_values = global_grid.Phase
    components = list(result_array.coords['component'])
    num_comps = len(components)
    comp_to_idx = {c: i for i, c in enumerate(components)}
    y_width = global_grid_Y_values.shape[-1]

    # Precompute grid_index axis mapping once
    grid_axis_map = []
    for lc in local_conds_keys:
        grid_axis_map.append(conds_keys.index(lc))
    for sv in state_variables:
        if sv in conds_keys:
            grid_axis_map.append(conds_keys.index(sv))
        else:
            # free state variable -> always index 0
            grid_axis_map.append(-1)

    # Precompute condition descriptors and reusable constraint arrays once
    str_conds_to_key = {s: k for s, k in zip(str_conds_keys, conds_keys)}
    sorted_coord_keys = sorted(result_array.coords.keys())
    chempot_specs = []   # (coord_idx, coord_vals, comp_idx)
    lincomb_specs = []   # (kind, coord_idx, coord_vals, row_idx, extra)
    fixed_chempot_list = []
    lincomb_rows = []
    molar_masses = phase_record_factory.molar_masses

    for coord_idx, str_cond_key in enumerate(sorted_coord_keys):
        cond_key = str_conds_to_key.get(str_cond_key)
        if cond_key is None:
            continue
        coord_vals = result_array.coords[str_cond_key]
        if isinstance(cond_key, IndependentPotential):
            continue
        if isinstance(cond_key, SiteFraction):
            continue
        elif isinstance(cond_key, ChemicalPotential):
            comp_idx = comp_to_idx[str(cond_key.species)]
            fixed_chempot_list.append(comp_idx)
            chempot_specs.append((coord_idx, coord_vals, comp_idx))
        elif isinstance(cond_key, MassFraction):
            comp_idx = comp_to_idx[str(cond_key.species)]
            row_idx = len(lincomb_rows)
            lincomb_rows.append(np.zeros(num_comps, dtype=np.float64))
            lincomb_specs.append(('massfrac', coord_idx, coord_vals, row_idx, comp_idx))
        elif isinstance(cond_key, MoleFraction):
            if cond_key.phase_name is not None:
                continue
            comp_idx = comp_to_idx[str(cond_key.species)]
            row_idx = len(lincomb_rows)
            vec = np.zeros(num_comps, dtype=np.float64)
            vec[comp_idx] = 1.0
            lincomb_rows.append(vec)
            lincomb_specs.append(('const_rhs', coord_idx, coord_vals, row_idx, 0.0))
        elif isinstance(cond_key, SystemMolesType):
            row_idx = len(lincomb_rows)
            lincomb_rows.append(np.ones(num_comps, dtype=np.float64))
            lincomb_specs.append(('const_rhs', coord_idx, coord_vals, row_idx, 0.0))
        elif isinstance(cond_key, LinearCombination):
            row_idx = len(lincomb_rows)
            vec = np.zeros(num_comps, dtype=np.float64)
            if cond_key.denominator == 1:
                rhs_offset = 0.0
                has_const = False
                for symbol_idx, symbol in enumerate(cond_key.symbols):
                    if symbol != 1:
                        vec[comp_to_idx[str(symbol.species)]] = cond_key.coefs[symbol_idx]
                    else:
                        rhs_offset = cond_key.coefs[symbol_idx]
                        has_const = True
                lincomb_rows.append(vec)
                lincomb_specs.append(('lincomb_const', coord_idx, coord_vals, row_idx, (has_const, rhs_offset)))
            else:
                denominator_idx = cond_key.symbols.index(cond_key.denominator)
                denom_comp_idx = comp_to_idx[str(cond_key.symbols[denominator_idx].species)]
                denom_base_coef = cond_key.coefs[denominator_idx]
                const_rhs_val = None
                for symbol_idx, symbol in enumerate(cond_key.symbols):
                    if symbol_idx == denominator_idx:
                        vec[denom_comp_idx] = denom_base_coef
                    elif symbol != 1:
                        vec[comp_to_idx[str(symbol.species)]] = cond_key.coefs[symbol_idx]
                    else:
                        if cond_key.coefs[symbol_idx] != 0:
                            raise ValueError(f'Unsupported condition {cond_key}')
                        const_rhs_val = -cond_key.coefs[symbol_idx]
                lincomb_rows.append(vec)
                lincomb_specs.append(('lincomb_ratio', coord_idx, coord_vals, row_idx, (denom_comp_idx, denom_base_coef, const_rhs_val)))
        else:
            raise ValueError(f'Unsupported condition {cond_key}')

    # Allocate reusable constraint arrays (preserve exact shapes as original np.atleast_2d / np.atleast_1d)
    if len(lincomb_rows) > 0:
        lincomb_coefs = np.ascontiguousarray(np.vstack(lincomb_rows), dtype=np.float64)
    else:
        lincomb_coefs = np.empty((1, 0), dtype=np.float64)
    # Count how many rhs entries are appended in the original code
    num_rhs = 0
    for kind, _, _, _, extra in lincomb_specs:
        if kind in ('massfrac', 'const_rhs'):
            num_rhs += 1
        elif kind == 'lincomb_const':
            if extra[0]:
                num_rhs += 1
        elif kind == 'lincomb_ratio':
            if extra[2] is not None:
                num_rhs += 1
    lincomb_rhs = np.zeros(num_rhs, dtype=np.float64)
    fixed_chempot_indices = np.array(fixed_chempot_list, dtype=np.uintp)

    # One search index per grid slice (state variables and phase-local conditions), shared by all conditions on
    # that slice during this call. It is not kept beyond the call, so later changes to the grid cannot make it stale.
    grid_slice_cache = {}

    last_grid_index = None
    hull_index = None
    cur_X = cur_GM = cur_Y = cur_Phase = None

    it = np.nditer(result_array_GM_values, flags=['multi_index'])
    while not it.finished:
        primary_index = it.multi_index
        grid_index = tuple(primary_index[ax] if ax >= 0 else 0 for ax in grid_axis_map)
        if grid_index != last_grid_index:
            last_grid_index = grid_index
            cached = grid_slice_cache.get(grid_index)
            if cached is None:
                cur_X = global_grid_X_values[grid_index]
                cur_GM = global_grid_GM_values[grid_index]
                cur_Y = global_grid_Y_values[grid_index]
                cur_Phase = global_grid_Phase_values[grid_index]
                hull_index = HullGridIndex(cur_X, cur_GM)
                grid_slice_cache[grid_index] = (hull_index, cur_X, cur_GM, cur_Y, cur_Phase)
            else:
                hull_index, cur_X, cur_GM, cur_Y, cur_Phase = cached

        idx_result_array_MU_values = result_array_MU_values[primary_index]
        idx_result_array_MU_values[:] = 0.0
        for coord_idx, coord_vals, comp_idx in chempot_specs:
            idx_result_array_MU_values[comp_idx] = coord_vals[primary_index[coord_idx]]

        rhs_pos = 0
        for kind, coord_idx, coord_vals, row_idx, extra in lincomb_specs:
            rhs = coord_vals[primary_index[coord_idx]]
            if kind == 'const_rhs':
                lincomb_rhs[rhs_pos] = rhs
                rhs_pos += 1
            elif kind == 'massfrac':
                row = lincomb_coefs[row_idx]
                row[:] = -rhs
                row[extra] += 1.0
                row *= molar_masses
                lincomb_rhs[rhs_pos] = 0.0
                rhs_pos += 1
            elif kind == 'lincomb_const':
                if extra[0]:
                    lincomb_rhs[rhs_pos] = rhs - extra[1]
                    rhs_pos += 1
            elif kind == 'lincomb_ratio':
                denom_comp_idx, denom_base_coef, const_rhs_val = extra
                lincomb_coefs[row_idx, denom_comp_idx] = denom_base_coef - rhs
                if const_rhs_val is not None:
                    lincomb_rhs[rhs_pos] = const_rhs_val
                    rhs_pos += 1

        idx_result_array_NP_values = result_array_NP_values[primary_index]
        idx_result_array_points_values = result_array_points_values[primary_index]

        result_array_GM_values[primary_index] = \
            hull_index.hyperplane_solve(idx_result_array_MU_values, fixed_chempot_indices,
                                        lincomb_coefs, lincomb_rhs,
                                        idx_result_array_NP_values, idx_result_array_points_values)
        # Copy phase values out
        pts = idx_result_array_points_values[:num_comps]
        phase_out = result_array_Phase_values[primary_index]
        x_out = result_array_X_values[primary_index]
        y_out = result_array_Y_values[primary_index]
        phase_out[:num_comps] = cur_Phase[pts]
        x_out[:num_comps] = cur_X[pts]
        y_out[:num_comps, :y_width] = cur_Y[pts]
        # Special case: Sometimes fictitious points slip into the result
        if '_FAKE_' in phase_out:
            new_energy = 0.0
            molesum = 0.0
            for idx in range(len(phase_out)):
                if phase_out[idx] == '_FAKE_':
                    phase_out[idx] = ''
                    x_out[idx] = np.nan
                    y_out[idx] = np.nan
                    idx_result_array_NP_values[idx] = np.nan
                else:
                    new_energy += idx_result_array_NP_values[idx] * cur_GM[idx_result_array_points_values[idx]]
                    molesum += idx_result_array_NP_values[idx]
            if molesum != 0:
                result_array_GM_values[primary_index] = new_energy / molesum
        it.iternext()
    result_array.remove('points')
    return result_array
