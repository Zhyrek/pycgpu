from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import os
import threading

import numpy as np

from pycalphad import variables as v
from pycalphad.core.calculate import _sample_phase_constitution
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.minimizer import SystemSpecification, advance_state
from pycalphad.core.utils import filter_phases, point_sample, unpack_species
from pycalphad.mapping._grid_eval import eval_rows, gm_function
from pycalphad.model import Model
from pycalphad.property_framework.metaproperties import DormantPhase


_CACHE_LOCK = threading.Lock()
_GRID_ATTR = "_mapping_global_min_grids"
_SESSIONS_ATTR = "_mapping_global_min_sessions"
_MAX_GM_CACHE_BYTES = 64 * 1024 * 1024
_ZERO_EQ_SOLN = np.zeros(1, dtype=np.float64)

# Grid GM evaluation is split over worker threads (the compiled functions run without
# the GIL). PYCALPHAD_MAPPING_THREADS sets the number of threads; 1 disables threading.
_DEFAULT_MAX_THREADS = 8
_MIN_ROWS_PER_TASK = 1024
_MIN_THREADED_ROWS = 4096
_POOL = None
_POOL_KEY = None
_POOL_LOCK = threading.Lock()
_ACTIVE_SESSIONS = 0  # mapping sessions running in this process (guarded by _POOL_LOCK)


def _num_threads():
    env = os.environ.get("PYCALPHAD_MAPPING_THREADS")
    if env is not None:
        try:
            return max(1, int(env))
        except ValueError:
            return 1
    try:
        n_cpu = len(os.sched_getaffinity(0))  # respects CPU affinity where available (Linux)
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    return max(1, min(_DEFAULT_MAX_THREADS, n_cpu))


def _get_pool(n_threads):
    """Module-level pool with at least n_threads workers, recreated after a fork (a
    forked child has no worker threads). A pool is never shut down here, since another
    thread may be using it; a replaced one just goes idle."""
    global _POOL, _POOL_KEY
    with _POOL_LOCK:
        pid = os.getpid()
        if _POOL is None or _POOL_KEY[0] != pid or _POOL_KEY[1] < n_threads:
            _POOL = ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="pycalphad-mapping")
            _POOL_KEY = (pid, n_threads)
        return _POOL


def _run_tasks(tasks, n_threads):
    """Run eval_rows(*task) for every task: the calling thread and up to n_threads - 1
    pool workers take tasks from a shared index until none are left."""
    lock = threading.Lock()
    next_task = [0]

    def work():
        while True:
            with lock:
                i = next_task[0]
                next_task[0] = i + 1
            if i >= len(tasks):
                return
            eval_rows(*tasks[i])

    pool = _get_pool(n_threads)
    futs = []
    for _ in range(min(n_threads, len(tasks)) - 1):
        try:
            futs.append(pool.submit(work))
        except RuntimeError:  # the pool was shut down meanwhile: the calling thread does the rest
            break
    try:
        work()
    finally:
        # never return (and release the grid's lock) with work in flight
        if futs:
            wait(futs)
    for fut in futs:
        fut.result()


def _is_reentrant(fast_function):
    # LLVM-compiled SymEngine functions are pure machine code (intermediates on the
    # stack), so concurrent calls are safe. The 'lambda' backend keeps CSE
    # intermediates in the visitor object and is not.
    return type(fast_function._objref).__name__ == "LLVMDouble"


class _PhaseGridEntry:
    __slots__ = ("phase_name", "pr", "start", "end", "n_pts", "pts", "dof", "x_depends_on_sv")

    def __init__(self, phase_name, pr, start, end, pts, dof, x_depends_on_sv):
        self.phase_name = phase_name
        self.pr = pr
        self.start = start
        self.end = end
        self.n_pts = end - start
        self.pts = pts
        self.dof = dof
        self.x_depends_on_sv = x_depends_on_sv


class _GlobalMinGrid:
    """The sample grid of the global-minimum check, built once per (PhaseRecordFactory, pdens, models).

    Holds what ``calculate(..., output='GM', pdens=pdens)`` recomputes on every call:
    the sampled site fractions (Halton/endmember sampling, deterministic), their mole
    fractions and dof buffers, plus an LRU of GM arrays keyed by the state variables.
    Phases are in sorted order and points in sampling order, as in calculate().
    """

    def __init__(self, dbf, comps, active_phases, models, phase_records, pdens):
        self.phase_records = phase_records
        self.sv_vars = tuple(phase_records.state_variables)
        self.sv_names = tuple(str(sv) for sv in self.sv_vars)
        self.sv_name_set = frozenset(self.sv_names)
        self.num_sv = len(self.sv_vars)
        self.n_index = self.sv_names.index("N") if "N" in self.sv_names else -1
        self.num_components = len(phase_records.nonvacant_elements)
        self.pdens = pdens

        sv_set = set(self.sv_vars)
        entries = []
        x_chunks = []
        offset = 0
        any_x_depends_on_sv = False

        for phase_name in active_phases:
            mod = models[phase_name]
            pr = phase_records[phase_name]
            pts = _sample_phase_constitution(mod, point_sample, True, pdens, {})
            pts = np.atleast_2d(pts)
            if pts.size == 0:
                continue
            n_pts = pts.shape[0]
            pts_c = np.ascontiguousarray(pts, dtype=np.float64)
            dof = np.empty((n_pts, self.num_sv + pr.phase_dof), dtype=np.float64)
            dof[:, :self.num_sv] = 1.0
            dof[:, self.num_sv:] = pts_c

            x_depends_on_sv = False
            if type(mod) is not Model:
                for el in pr.nonvacant_elements:
                    if not mod.moles(el, per_formula_unit=False).free_symbols.isdisjoint(sv_set):
                        x_depends_on_sv = True
                        any_x_depends_on_sv = True
                        break

            phase_x_f = np.zeros((n_pts, self.num_components), dtype=np.float64, order="F")
            for el_idx in range(self.num_components):
                pr.mass_obj_2d(phase_x_f[:, el_idx], dof, el_idx)
            x_chunks.append(np.ascontiguousarray(phase_x_f))

            entries.append(_PhaseGridEntry(
                phase_name=phase_name,
                pr=pr,
                start=offset,
                end=offset + n_pts,
                pts=pts_c,
                dof=dof,
                x_depends_on_sv=x_depends_on_sv,
            ))
            offset += n_pts

        self.entries = tuple(entries)
        # Keep the sampled Models alive: the cache key uses their id()
        self.models = tuple(models[e.phase_name] for e in entries)
        self.phase_ids = np.concatenate([np.full(e.n_pts, i, dtype=np.intp) for i, e in enumerate(entries)]) \
            if entries else np.empty(0, dtype=np.intp)
        self.n_total = offset
        self.any_x_depends_on_sv = any_x_depends_on_sv
        if x_chunks:
            self.all_X = np.ascontiguousarray(np.concatenate(x_chunks, axis=0), dtype=np.float64)
        else:
            self.all_X = np.empty((0, self.num_components), dtype=np.float64)

        self._lock = threading.Lock()
        self._cached_params = np.array(phase_records.param_values, dtype=np.float64, copy=True) if hasattr(phase_records, "param_values") else np.empty(0, dtype=np.float64)
        self._gm_cache: OrderedDict[tuple[float, ...], np.ndarray] = OrderedDict()
        bytes_per_entry = max(1, self.n_total * 8)
        self._max_cache_entries = max(1, min(1024, _MAX_GM_CACHE_BYTES // bytes_per_entry))

        self._dormant_specs = {}
        self._gm_funcs = None

    def _dormant_spec(self, system_amount: float):
        """SystemSpecification equal to the one DormantPhase builds through Solver.get_system_spec
        (all state variables and all chemical potentials fixed, no composition conditions).
        It is immutable, so one instance per system amount is shared."""
        spec = self._dormant_specs.get(system_amount)
        if spec is None:
            spec = SystemSpecification(
                self.num_sv, self.num_components, system_amount,
                np.zeros(self.num_components, dtype=np.float64),  # only read by solve_state, which is not called
                np.empty((0, self.num_components), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.arange(self.num_components, dtype=np.int32),
                np.arange(self.num_sv, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                debugging_output=False,
            )
            self._dormant_specs[system_amount] = spec
        return spec

    def dormant_driving_force(self, entry: _PhaseGridEntry, local_idx: int,
                              point_sv: np.ndarray, eq_sv: np.ndarray, mu: np.ndarray):
        """Driving force of the sampled point after DormantPhase's internal minimization.

        Same steps, in the same order, as ``point.get_property(DormantPhase(cs, None).driving_force)``
        in ``_find_global_min_cs``, minus the per-call Solver/spec construction.
        Returns (CompositionSet, driving force).
        """
        test_cs = CompositionSet(entry.pr)
        test_cs.update(np.array(entry.pts[local_idx], dtype=np.float64), 1.0, point_sv)
        # DormantPhase: Solver._fix_state_variables_in_compsets with the first stable compset's state variables
        test_cs.dof[:self.num_sv] = eq_sv
        spec = self._dormant_spec(float(eq_sv[self.n_index]) if self.n_index >= 0 else 1.0)
        state = spec.get_new_state([test_cs])
        state.chemical_potentials[:] = mu
        state.recompute(spec)
        for iteration in range(DormantPhase.max_iterations):
            state.iteration = iteration
            state.iterations_since_last_phase_change = iteration
            if spec.check_convergence(state):
                break
            advance_state(spec, state, _ZERO_EQ_SOLN, 1.0)
            state.recompute(spec)
        test_cs = state.compsets[0]
        if test_cs.NP == 0 and not test_cs.fixed:
            return test_cs, float('nan')  # DrivingForce skips such a compset and reports NaN
        return test_cs, np.dot(mu, test_cs.X) - test_cs.energy

    def _check_param_invalidation_locked(self):
        if hasattr(self.phase_records, "param_values"):
            cur_params = self.phase_records.param_values
            if not np.array_equal(self._cached_params, cur_params):
                self._gm_cache.clear()
                self._cached_params = np.array(cur_params, dtype=np.float64, copy=True)

    def evaluate(self, sv_vals: np.ndarray, sv_key: tuple[float, ...]):
        with self._lock:
            self._check_param_invalidation_locked()
            if (not self.any_x_depends_on_sv) and (sv_key in self._gm_cache):
                gm = self._gm_cache[sv_key]
                self._gm_cache.move_to_end(sv_key)
                return self.all_X, gm

            gm = np.zeros(self.n_total, dtype=np.float64)
            x_out = self.all_X.copy() if self.any_x_depends_on_sv else self.all_X
            num_comp = self.num_components
            self._eval_gm_locked(gm, sv_vals)
            for entry in self.entries:
                if entry.x_depends_on_sv:
                    dof = entry.dof
                    dof[:, :self.num_sv] = sv_vals
                    phase_x_f = np.zeros((entry.n_pts, num_comp), dtype=np.float64, order="F")
                    for el_idx in range(num_comp):
                        entry.pr.mass_obj_2d(phase_x_f[:, el_idx], dof, el_idx)
                    x_out[entry.start:entry.end, :] = phase_x_f

            if not self.any_x_depends_on_sv:
                self._gm_cache[sv_key] = gm
                if len(self._gm_cache) > self._max_cache_entries:
                    self._gm_cache.popitem(last=False)
            return x_out, gm

    def _eval_gm_locked(self, gm, sv_vals):
        """gm[entry rows] = GM of every grid point at the state variables sv_vals.

        Each point is the same compiled-function call on the same input row as
        PhaseRecord.prop_2d makes; rows are split over worker threads when the
        function is reentrant.
        """
        if self._gm_funcs is None:
            self._gm_funcs = [gm_function(entry.pr) for entry in self.entries]
        n_threads = _num_threads()
        threaded = n_threads > 1 and self.n_total >= _MIN_THREADED_ROWS
        # Row ranges of about equal size, several per thread (cores differ in speed), never crossing phases
        rows_per_task = max(_MIN_ROWS_PER_TASK, -(-self.n_total // (8 * n_threads))) if threaded else self.n_total
        sv_vals = np.ascontiguousarray(sv_vals, dtype=np.float64)
        tasks = []
        for entry, func in zip(self.entries, self._gm_funcs):
            out = gm[entry.start:entry.end]
            if func is None:  # parameters: prop_2d appends them to each row
                entry.dof[:, :self.num_sv] = sv_vals
                entry.pr.prop_2d(out, entry.dof, b"GM")
            elif threaded and _is_reentrant(func):
                for a in range(0, entry.n_pts, rows_per_task):
                    tasks.append((func, out, sv_vals, entry.pts, a, min(a + rows_per_task, entry.n_pts)))
            else:
                eval_rows(func, out, sv_vals, entry.pts, 0, entry.n_pts)
        if len(tasks) > 1:
            _run_tasks(tasks, n_threads)
        elif tasks:
            eval_rows(*tasks[0])

    def select_candidates(self, dGs: np.ndarray, num_candidates: int):
        """Return [(entry, local_idx, sampled_dG)] for each unique phase among the top num_candidates samples.

        This is the selection in ``_find_global_min_cs`` verbatim (same partition, same
        stable argsort, same NaN behaviour), with integer phase ids in place of the
        phase-name array. Entries are in sorted phase-name order, as ``np.unique`` on
        the names would return them.
        """
        num_candidates = min(num_candidates, dGs.shape[0])
        threshold = np.partition(dGs, -num_candidates)[-num_candidates]
        top_indices = np.flatnonzero(dGs >= threshold)
        sorted_indices = top_indices[np.argsort(dGs[top_indices], kind='stable')[::-1]][:num_candidates]
        sorted_phase_ids = self.phase_ids[sorted_indices]
        out = []
        for p in np.unique(sorted_phase_ids):
            index = int(sorted_indices[np.argmax(sorted_phase_ids == p)])
            entry = self.entries[int(p)]
            out.append((entry, index - entry.start, float(dGs[index])))
        return out


def get_global_min_grid(system_info: dict, pdens: int):
    """Return a cached _GlobalMinGrid for (system_info, pdens), or None to fall back to calculate()."""
    if system_info is None:
        return None
    dbf = system_info.get("dbf")
    comps = system_info.get("comps")
    phases = system_info.get("phases")
    models = system_info.get("models")
    phase_records = system_info.get("phase_records")
    if phase_records is None or not isinstance(models, Mapping):
        return None
    if not hasattr(phase_records, "state_variables") or not hasattr(phase_records, "nonvacant_elements"):
        return None

    # Fast path: check system_info local cache first to avoid filter_phases/unpack_species every call
    # The memo is only valid while system_info still holds the very same objects.
    ident = (id(dbf), id(comps), id(phases), id(models), id(phase_records))
    local_cache = system_info.get("_global_min_grid_cache")
    if local_cache is not None:
        cached = local_cache.get(pdens)
        if cached is not None and cached[0] == ident:
            return cached[1]

    if isinstance(phases, str):
        phases = [phases]
    if isinstance(comps, (str, v.Species)):
        comps = [comps]
    sp_comps = sorted(unpack_species(dbf, comps))
    active_phases = tuple(sorted(filter_phases(dbf, sp_comps, phases)))
    if len(active_phases) == 0:
        return None
    if any(not isinstance(models.get(p), Model) for p in active_phases):
        return None

    model_key = tuple((p, id(models[p])) for p in active_phases)
    sub_key = (pdens, model_key)

    # The grids live on the PhaseRecordFactory itself, so they are freed with it. (A
    # WeakKeyDictionary keyed on the factory would never release it: the grid's
    # PhaseRecords reference their factory.)
    grid = None
    with _CACHE_LOCK:
        per_prf = getattr(phase_records, _GRID_ATTR, None)
        if per_prf is None:
            per_prf = {}
            try:
                setattr(phase_records, _GRID_ATTR, per_prf)
            except AttributeError:
                per_prf = None
        if per_prf is not None:
            grid = per_prf.get(sub_key)

    if grid is None:
        grid = _GlobalMinGrid(dbf, sp_comps, active_phases, models, phase_records, pdens)
        if grid.n_total == 0:
            return None
        with _CACHE_LOCK:
            if per_prf is not None:
                existing = per_prf.get(sub_key)
                if existing is not None:
                    grid = existing
                else:
                    per_prf[sub_key] = grid

    # Also store on system_info for O(1) lookup without filter_phases on subsequent steps
    # (the grid holds phase_records and the models alive, and system_info holds the rest,
    # so the ids in `ident` cannot be reused while the memo entry exists)
    if local_cache is None:
        system_info["_global_min_grid_cache"] = {pdens: (ident, grid)}
    else:
        local_cache[pdens] = (ident, grid)
    return grid


@contextmanager
def mapping_session(system_info: dict):
    """Keep the grids of system_info's PhaseRecordFactory while mapping runs (sessions nest,
    e.g. the step maps that find starting points share the factory) and release them, with
    their GM caches, when the outermost session ends. The worker threads are shut down when
    no session is running in the process."""
    global _ACTIVE_SESSIONS, _POOL, _POOL_KEY
    with _POOL_LOCK:
        _ACTIVE_SESSIONS += 1
    phase_records = system_info.get("phase_records") if system_info is not None else None
    if phase_records is not None:
        with _CACHE_LOCK:
            try:
                setattr(phase_records, _SESSIONS_ATTR, getattr(phase_records, _SESSIONS_ATTR, 0) + 1)
            except AttributeError:
                phase_records = None
    try:
        yield
    finally:
        if phase_records is not None:
            with _CACHE_LOCK:
                n = getattr(phase_records, _SESSIONS_ATTR) - 1
                setattr(phase_records, _SESSIONS_ATTR, n)
                if n == 0:
                    grids = getattr(phase_records, _GRID_ATTR, None)
                    if grids is not None:
                        grids.clear()
            system_info.pop("_global_min_grid_cache", None)
        # No idle worker threads are left behind once no mapping is running
        pool = None
        with _POOL_LOCK:
            _ACTIVE_SESSIONS -= 1
            if _ACTIVE_SESSIONS == 0 and _POOL is not None:
                pool, _POOL, _POOL_KEY = _POOL, None, None
        if pool is not None:
            pool.shutdown(wait=False)
