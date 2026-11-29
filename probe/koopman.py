from dataclasses import dataclass, field

import numpy as np
from KoopmanismResponse.EDMD.EDMD import TSVD, Edmd_Fourier

from .lorenz63 import TAU

K_MAX = 4                            # Fourier wave vectors |k_i| <= 4: 9^3 = 729 functions
REL_THRESH = 1e-4                    # TSVD keeps singular values of the Gram matrix above 1e-4 x the largest
N_LAGS = 200                         # G_x(t) on t = 0, TAU, ..., 199 TAU
N_RES = 8                            # ResDMD residuals of the 8 leading eigenpairs
X_FIELD = np.array([1.0, 0.0, 0.0])  # perturbation field X(x) = e_x; the observable is f(x) = x


@dataclass
class Probe:
    lam: np.ndarray        # continuous-time eigenvalues log(nu)/TAU, by |nu| descending
    G: np.ndarray          # Green's function G_x(t), t = 0, TAU, ..., 199 TAU
    chi0: float            # static susceptibility TAU sum_{t>=0} G_x(t), summed in closed form
    residuals: np.ndarray  # ResDMD residuals of the N_RES leading eigenpairs
    lo: np.ndarray         # box map of the fitted trajectory
    hi: np.ndarray
    coef: np.ndarray       # eigenfunctions in the dictionary: phi(x) = psi(box(x)) @ coef
    edmd: Edmd_Fourier = field(repr=False)

    def eigenfunctions(self, X, modes):
        return self.edmd.evaluate_dictionary_batch(_box(X, self.lo, self.hi)) @ self.coef[:, modes]


def _box(X, lo, hi):
    # the Fourier dictionary is periodic on [0, 1]^3, so the data sit inside [0.05, 0.95]
    return (X - lo) / (hi - lo + 1e-6) * 0.9 + 0.05


def fit_probe(traj):
    """Fourier-EDMD on one trajectory sampled at TAU: spectrum, Green's function, chi(0), residuals."""
    lo, hi = traj.min(axis=0), traj.max(axis=0)
    box = _box(traj, lo, hi)
    edmd = Edmd_Fourier()
    edmd.dimension, edmd.max_wave_vector, edmd.box_length, edmd.flight_time = 3, K_MAX, 1.0, 1
    edmd._set_indices()
    edmd.perform_edmd(box, show_progress=False)
    tsvd = TSVD(rel_threshold=REL_THRESH)
    tsvd.decompose(edmd)
    tsvd.get_spectral_properties()
    nu, W, U, s = tsvd.eigenvalues, tsvd.reduced_right_eigvecs, tsvd.Ur, tsvd.Sr

    psi = edmd.evaluate_dictionary_batch(box)
    G_pinv = U @ np.diag(1.0 / s) @ U.conj().T

    def to_modes(c):  # mu0 inner products <psi_k, g> -> coefficients of g on the eigenfunctions
        return tsvd.reduced_left_eigvecs.conj().T @ tsvd.project_reduced_space(G_pinv @ c)

    f = traj[:, 0] - traj[:, 0].mean()
    alpha = to_modes((psi.conj() * f[:, None]).mean(axis=0))
    X_box = 0.9 / (hi - lo + 1e-6) * X_FIELD
    k = np.asarray(edmd.indices, dtype=float)
    # Gamma = -div(rho0 X)/rho0, projected by parts: <psi_k, Gamma> = -i 2pi (k . X) <psi_k^*>
    gamma = to_modes(-1j * 2.0 * np.pi * (k @ X_box) * psi.conj().mean(axis=0))

    # mode 0 is the stationary mode (nu ~ 1); a finite basis leaves a spurious gamma_0 that 1/(1 - nu_0) blows up
    M = (W.conj().T @ W)[1:, 1:]
    chi0 = TAU * np.real(gamma[1:].conj() @ (M @ (alpha[1:] / (1.0 - nu[1:].astype(complex)))))
    t = np.arange(N_LAGS).astype(complex)
    G = np.real(gamma[1:].conj() @ (M @ (alpha[1:, None] * nu[1:, None] ** t)))

    coef = U @ np.diag(1.0 / np.sqrt(s)) @ W
    # ResDMD (Colbrook and Townsend): res^2 = (v^H L v - 2 Re(nu^* v^H A v) + |nu|^2 v^H G v) / v^H G v,
    # with L the Gram matrix of the dictionary one step ahead
    Y = psi[1:]
    L = Y.conj().T @ Y / len(Y)
    V, n = coef[:, :N_RES], nu[:N_RES]

    def quad(B):  # v^H B v for each column v of V
        return np.einsum("ik,ik->k", V.conj(), B @ V)

    g = quad(edmd.G).real
    residuals = np.sqrt(np.maximum(quad(L).real - 2 * np.real(n.conj() * quad(edmd.A)) + abs(n) ** 2 * g, 0) / g)

    return Probe(np.log(nu + 0j) / TAU, G, float(chi0), residuals, lo, hi, coef, edmd)
