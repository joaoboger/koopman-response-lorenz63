import numpy as np
from numba import njit

from probe import fit_probe, simulate


@njit
def ou(x):
    return -x


def test_probe_recovers_ornstein_uhlenbeck():
    # dx = -x dt + 2 dW: stationary variance 2, Koopman eigenvalues -1 (x3), -2, ...;
    # for f(x) = x and X(x) = e_x, G_x(t) = exp(-t) and chi(0) = 1
    traj = simulate(seed=1, T=1000.0, drift=ou)[100:]
    np.testing.assert_allclose(traj.var(axis=0), 2.0, rtol=0.1)
    p = fit_probe(traj)
    assert abs(p.G[0] - 1) < 0.03
    assert abs(p.chi0 - 1) < 0.03
    np.testing.assert_allclose(p.lam[1:4], -1.0, atol=0.1)
