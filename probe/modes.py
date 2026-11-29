from itertools import combinations

import numpy as np

N_LEAD = 6        # the test covers the six leading groups
STATIC = 0.05     # |lambda| below this: the stationary mode, not tested
REAL = 1e-3       # |Im lambda| below this: a real mode
PARTNER = 1e-2    # tolerance on Re and Im for complex-conjugate partners
NEAREST = 0.3     # a merged pair needs a probe pair within this frequency of each reference frequency


def groups(lam):
    """The N_LEAD leading groups, as index tuples: a real mode, or a conjugate pair (Im >= 0 first)."""
    idx = [i for i in range(len(lam)) if abs(lam[i]) > STATIC]
    out, used = [], set()
    for a, i in enumerate(idx):
        if len(out) == N_LEAD:
            break
        if i in used:
            continue
        used.add(i)
        j = next((j for j in idx[a + 1:] if j not in used and abs(lam[i].real - lam[j].real) < PARTNER
                  and abs(lam[i].imag + lam[j].imag) < PARTNER), None)
        if abs(lam[i].imag) < REAL or j is None:
            out.append((i,))
        else:
            used.add(j)
            out.append((i, j) if lam[i].imag >= 0 else (j, i))
    return out


def _freq(lam, g):
    return abs(lam[g[0]].imag)


def merged_pairs(reference):
    """Pairs of oscillating reference groups (a, b) whose resonances overlap: |w_a - w_b| < |Re l_a| + |Re l_b|."""
    lam, gs = reference.lam, groups(reference.lam)
    return [(a, b) for a, b in combinations(range(len(gs)), 2)
            if min(_freq(lam, gs[a]), _freq(lam, gs[b])) >= REAL
            and abs(_freq(lam, gs[a]) - _freq(lam, gs[b])) < abs(lam[gs[a][0]].real) + abs(lam[gs[b][0]].real)]


def _basis(probe, X, modes):
    # orthonormal in the mu0 inner product, with mu0 sampled by the rows of X
    return np.linalg.qr(probe.eigenfunctions(X, list(modes)) / np.sqrt(len(X)))[0]


def _overlap(Qa, Qb):
    # mean cosine of the principal angles between the two subspaces
    return np.linalg.svd(Qa.conj().T @ Qb, compute_uv=False).mean()


def mode_overlaps(probe, reference, X_grid):
    """Eigenfunction overlap with each reference group (best among the probe's groups), then with each
    merged pair (joint subspace of the two probe pairs nearest in frequency; nan if there are none)."""
    rg, pg = groups(reference.lam), groups(probe.lam)
    Qr, Qp = [_basis(reference, X_grid, g) for g in rg], [_basis(probe, X_grid, g) for g in pg]
    out = [max((_overlap(qr, qp) for qp in Qp), default=0.0) for qr in Qr]
    pairs = [g for g in pg if _freq(probe.lam, g) >= REAL]
    for a, b in merged_pairs(reference):
        w = [_freq(reference.lam, rg[a]), _freq(reference.lam, rg[b])]
        near = [min(pairs, key=lambda g: abs(_freq(probe.lam, g) - wc), default=None) for wc in w]
        found = None not in near and near[0] != near[1] and all(
            abs(_freq(probe.lam, g) - wc) < NEAREST for g, wc in zip(near, w))
        out.append(_overlap(_basis(reference, X_grid, rg[a] + rg[b]), _basis(probe, X_grid, near[0] + near[1]))
                   if found else np.nan)
    return np.array(out)


def thresholds(reference, calibration, X_grid):
    """Pass thresholds from independent truth probes: mean - 3 std of their overlaps, clipped to [0.5, 0.99]."""
    o = np.array([mode_overlaps(c, reference, X_grid) for c in calibration])
    return np.clip(o.mean(axis=0) - 3 * o.std(axis=0), 0.5, 0.99)
