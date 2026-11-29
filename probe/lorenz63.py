import numpy as np
from numba import njit

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
S = 2.0                # noise amplitude: dx = F(x) dt + S dW
DT = 0.001             # Euler-Maruyama step
EVERY = 100            # keep every 100th step
TAU = DT * EVERY       # sampling interval of the trajectories the probe sees
X_START, SPINUP_SEED, SPINUP_STEPS = (1.0, 0.0, 0.0), 42, 100_000


@njit
def lorenz(x):
    return np.array([SIGMA * (x[1] - x[0]), x[0] * (RHO - x[2]) - x[1], x[0] * x[1] - BETA * x[2]])


@njit
def _euler_maruyama(x, noise, every, drift):
    out = np.empty((len(noise) // every + 1, 3))
    out[0] = x
    for i in range(len(noise)):
        x = x + DT * drift(x) + S * np.sqrt(DT) * noise[i]
        if (i + 1) % every == 0:
            out[(i + 1) // every] = x
    return out


def simulate(seed, T, drift=lorenz, every=EVERY):
    """Samples of dx = drift(x) dt + S dW over T time units, every `every` steps, noise from `seed`.

    Every run starts from the same point: the true system spun up for 100 time units."""
    spinup = np.random.default_rng(SPINUP_SEED).standard_normal((SPINUP_STEPS, 3))
    x0 = _euler_maruyama(np.array(X_START), spinup, SPINUP_STEPS, lorenz)[-1]
    noise = np.random.default_rng(seed).standard_normal((round(T / DT), 3))
    return _euler_maruyama(x0, noise, every, drift)
