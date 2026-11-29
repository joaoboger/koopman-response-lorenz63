import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from probe import TAU, fit_probe, mode_overlaps, simulate, thresholds

ROOT = Path(__file__).resolve().parents[1]
T = 10_000.0                        # every trajectory in the paper: 1e4 time units, 100001 samples
REF_SEED, GRID_SEED, N_GRID = 101, 909, 20_000
CALIBRATION_SEEDS = range(1000, 1016)
RTOL = 1e-8

pytestmark = pytest.mark.slow


def record(name):
    return json.loads((ROOT / "tests" / "records" / f"{name}.json").read_text())


def upper(z):
    # conjugate partners have equal |nu| and equal residuals, so rounding decides which one comes first
    # (and which one falls past the last recorded index): compare on the upper half plane
    return z.real + 1j * abs(z.imag)


def sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def reference():
    return fit_probe(simulate(REF_SEED, T))


@pytest.fixture(scope="module")
def X_grid():
    traj = simulate(GRID_SEED, T)
    return traj[np.random.default_rng(GRID_SEED).choice(len(traj), N_GRID, replace=False)]


def check(probe, overlaps, rec):
    inst, mm = rec["instrument"], rec["mode_matching"]
    expected = [m["overlap"] for m in mm["per_mode"]] + [m["overlap"] for m in mm["merged"]]
    lead = inst["leading_modes"]
    lam = upper(np.array([m["re"] + 1j * m["im"] for m in lead]))
    i = np.array([np.argmin(abs(upper(probe.lam[:len(lam)]) - l)) for l in lam])
    print(f"\n{rec['model']} k={rec['k']}: reproduced / record")
    print(f"  chi(0)   {probe.chi0:.15f} / {inst['chi0_closed_form']:.15f}")
    print(f"  G_x(0)   {probe.G[0]:.15f} / {inst['G_x0']:.15f}")
    for l, r, li, ri in zip(lam, [m["residual"] for m in lead], upper(probe.lam[i]), probe.residuals[i]):
        print(f"  lambda   {li.real:+.12f}{li.imag:+.12f}i / {l.real:+.12f}{l.imag:+.12f}i   residual {ri:.12f} / {r:.12f}")
    print("  overlaps", np.array2string(overlaps, precision=12), "/", np.array2string(np.array(expected), precision=12))

    assert len(probe.lam) == inst["retained_rank"]
    np.testing.assert_allclose(probe.chi0, inst["chi0_closed_form"], rtol=RTOL)
    np.testing.assert_allclose(TAU * probe.G.sum(), inst["chi0_truncated_sum"], rtol=RTOL)
    np.testing.assert_allclose(probe.G[0], inst["G_x0"], rtol=RTOL)
    assert np.all(abs(upper(probe.lam[i]) - lam) <= RTOL * abs(lam))
    np.testing.assert_allclose(probe.residuals[i], [m["residual"] for m in lead], rtol=RTOL)
    np.testing.assert_allclose(overlaps, expected, rtol=RTOL)


def test_truth(reference, X_grid):
    rec = record("true_seed0")
    traj = simulate(rec["provenance"]["seeds"]["rollout_seed"], T)
    assert sha256(traj) == rec["provenance"]["trajectory"]["sha256"]
    probe = fit_probe(traj)
    check(probe, mode_overlaps(probe, reference, X_grid), rec)


def test_sindy_rollout(reference, X_grid):
    rec = record("sindy_full_seed9")
    path = ROOT / rec["provenance"]["trajectory"]["path"]
    if not path.exists():
        pytest.skip(f"needs the float64 rollout at {path.relative_to(ROOT)}")
    traj = np.load(path)["traj"]
    assert sha256(traj) == rec["provenance"]["trajectory"]["sha256"]
    probe = fit_probe(traj)
    check(probe, mode_overlaps(probe, reference, X_grid), rec)


def test_thresholds(reference, X_grid):
    mm = record("true_seed0")["mode_matching"]
    calibration = [fit_probe(simulate(s, T)) for s in CALIBRATION_SEEDS]
    thr = thresholds(reference, calibration, X_grid)
    expected = [m["threshold"] for m in mm["per_mode"]] + [m["threshold"] for m in mm["merged"]]
    print("\nthresholds", np.array2string(thr, precision=12), "/", np.array2string(np.array(expected), precision=12))
    np.testing.assert_allclose(thr, expected, rtol=RTOL)
