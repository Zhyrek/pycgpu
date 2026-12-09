"""
Tests for the hull search in pycalphad.core.hyperplane: the per-slice index (block bounds and the memo
of search results shared by conditions) must give exactly what an independent solve of each condition
gives, whatever the order of the conditions and however the points are laid out.
"""
import numpy as np
import pytest
from pycalphad.core.hyperplane import hyperplane, HullGridIndex


def _grid(num_components, num_points, seed, quantize=None, duplicates=0):
    rng = np.random.default_rng(seed)
    X = rng.dirichlet(np.full(num_components, 0.4), size=num_points)
    X[rng.random(X.shape) < 0.2] = 0.0
    X[np.arange(num_points), rng.integers(0, num_components, num_points)] += 0.05
    X /= X.sum(axis=1, keepdims=True)
    G = -1e4 * rng.random(num_points) + 2e4 * (X ** 2).sum(axis=1)
    if quantize is not None:
        G = np.round(G / quantize) * quantize
    if duplicates > 0:
        dup = rng.integers(0, num_points, size=duplicates)
        X = np.concatenate([X, X[dup]])
        G = np.concatenate([G, G[dup]])
    # Fictitious points first, as calculate(fake_points=True) lays them out
    X = np.ascontiguousarray(np.concatenate([np.eye(num_components), X]))
    G = np.ascontiguousarray(np.concatenate([np.full(num_components, 1e10), G]))
    return X, G


def _molefrac_conditions(num_components, num_conditions, seed):
    "N=1 and one mole fraction per independent component"
    rng = np.random.default_rng(seed)
    out = []
    for target in np.round(rng.dirichlet(np.ones(num_components), size=num_conditions), 2):
        coefs = np.zeros((num_components, num_components))
        rhs = np.zeros(num_components)
        coefs[0] = 1
        rhs[0] = 1
        for i in range(num_components - 1):
            coefs[i + 1, i] = 1
            rhs[i + 1] = target[i]
        out.append((np.zeros(num_components), np.zeros(0, dtype=np.uintp), coefs, rhs))
    return out


def _chempot_conditions(num_components, num_conditions, seed):
    "One fixed chemical potential, N=1 and mole fractions for the rest"
    rng = np.random.default_rng(seed)
    fixed = int(rng.integers(0, num_components))
    free = [i for i in range(num_components) if i != fixed]
    out = []
    for target in np.round(rng.dirichlet(np.ones(num_components), size=num_conditions), 2):
        mu = np.zeros(num_components)
        mu[fixed] = -2e4 * rng.random()
        coefs = np.zeros((num_components - 1, num_components))
        rhs = np.zeros(num_components - 1)
        coefs[0] = 1
        rhs[0] = 1
        for k, i in enumerate(free[:-1]):
            coefs[k + 1, i] = 1
            rhs[k + 1] = target[k] / 2
        out.append((mu, np.array([fixed], dtype=np.uintp), coefs, rhs))
    return out


def _solve(solver, num_components, condition):
    mu, fixed, coefs, rhs = condition
    mu = mu.copy()
    fractions = np.zeros(num_components + 1)
    simplex = np.zeros(num_components + 1, dtype=np.int32)
    energy = solver(mu, fixed, coefs, rhs, fractions, simplex)
    return energy, mu, fractions, simplex


def _assert_identical(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


@pytest.mark.parametrize('num_components', [2, 3, 6, 10])
@pytest.mark.parametrize('make_conditions', [_molefrac_conditions, _chempot_conditions])
def test_shared_index_matches_independent_solves(num_components, make_conditions):
    "Many conditions on one index (memo and block bounds reused) give exactly the per-condition result"
    if make_conditions is _chempot_conditions and num_components < 3:
        pytest.skip('needs at least two free components')
    X, G = _grid(num_components, 3000, seed=num_components, quantize=50.0, duplicates=500)
    conditions = make_conditions(num_components, 30, seed=7)
    independent = [_solve(lambda *a: hyperplane(X, G, *a), num_components, c) for c in conditions]
    index = HullGridIndex(X, G)
    shared = [_solve(index.hyperplane_solve, num_components, c) for c in conditions]
    for a, b in zip(independent, shared):
        _assert_identical(a, b)
    # Reverse order on a fresh index: the cached state differs, the results must not
    index = HullGridIndex(X, G)
    reverse = [_solve(index.hyperplane_solve, num_components, c) for c in conditions[::-1]][::-1]
    for a, b in zip(independent, reverse):
        _assert_identical(a, b)
    if make_conditions is _molefrac_conditions:
        # all conditions start from the same fictitious simplex, so searches repeat
        assert index.stat_memo_hits > 0


@pytest.mark.parametrize('num_components', [3, 6])
def test_block_layout_does_not_change_result(num_components):
    "Permuting the (non-fictitious) points changes which blocks get skipped, not the points found"
    X, G = _grid(num_components, 5000, seed=100 + num_components)
    conditions = _molefrac_conditions(num_components, 20, seed=3)
    rng = np.random.default_rng(5)
    perm = np.concatenate([np.arange(num_components), num_components + rng.permutation(len(G) - num_components)])
    Xp, Gp = np.ascontiguousarray(X[perm]), np.ascontiguousarray(G[perm])
    index, index_p = HullGridIndex(X, G), HullGridIndex(Xp, Gp)
    for c in conditions:
        energy, mu, fractions, simplex = _solve(index.hyperplane_solve, num_components, c)
        energy_p, mu_p, fractions_p, simplex_p = _solve(index_p.hyperplane_solve, num_components, c)
        np.testing.assert_array_equal(perm[simplex_p[:num_components]], simplex[:num_components])
        _assert_identical((energy, mu, fractions), (energy_p, mu_p, fractions_p))
    # Pruning happened: fewer blocks evaluated than a full scan per search
    assert index.stat_blocks_evaled < index.stat_blocks_checked


def test_ties_go_to_lowest_index():
    "Exact duplicates of the stable points: the first copy is always chosen"
    X, G = _grid(3, 400, seed=11)
    target = _molefrac_conditions(3, 1, seed=1)[0]
    _, _, _, simplex = _solve(lambda *a: hyperplane(X, G, *a), 3, target)
    chosen = simplex[:3]
    # Append copies of every point after the originals; the chosen points must stay the originals
    X2 = np.ascontiguousarray(np.concatenate([X, X[3:]]))
    G2 = np.ascontiguousarray(np.concatenate([G, G[3:]]))
    index = HullGridIndex(X2, G2)
    _, _, _, simplex2 = _solve(index.hyperplane_solve, 3, target)
    np.testing.assert_array_equal(simplex2[:3], chosen)
    # Copies in reverse order placed before the originals: the copies are found
    n = len(G) - 3
    X3 = np.ascontiguousarray(np.concatenate([X[:3], X[3:][::-1], X[3:]]))
    G3 = np.ascontiguousarray(np.concatenate([G[:3], G[3:][::-1], G[3:]]))
    _, _, _, simplex3 = _solve(HullGridIndex(X3, G3).hyperplane_solve, 3, target)
    expected = np.where(chosen < 3, chosen, 3 + (n - 1 - (chosen - 3)))
    np.testing.assert_array_equal(simplex3[:3], expected)


def test_nonfinite_and_huge_values():
    "Blocks with NaN, infinite or huge energies are always scanned, never bounded"
    X, G = _grid(3, 2000, seed=21)
    G = G.copy()
    G[100:140] = np.nan
    G[500] = np.inf
    G[900:910] = 1e150
    G = np.ascontiguousarray(G)
    conditions = _molefrac_conditions(3, 15, seed=9)
    independent = [_solve(lambda *a: hyperplane(X, G, *a), 3, c) for c in conditions]
    index = HullGridIndex(X, G)
    for c, expected in zip(conditions, independent):
        result = _solve(index.hyperplane_solve, 3, c)
        _assert_identical(expected, result)
        assert np.all(np.isfinite(result[1]))
