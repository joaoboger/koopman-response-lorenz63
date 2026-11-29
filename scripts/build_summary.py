"""Condense the paper's per-rollout run records into data/summary.json, the only input of the figures.

    python scripts/build_summary.py <results/camera_ready of the research code>

The run records (about 1100 JSON files, one per rollout) are not part of this repository.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

MODELS = {"true": "Truth", "sindy_full": "SINDy", "mlp_drift": "MLP-drift", "mlp_flow": "MLP-flow",
          "rc_flowmap": "Reservoir computer", "node": "Neural ODE", "nsde": "Neural SDE"}
SCORED = ("OK", "ONE-WING")
Q = (5, 95)


def runs(src, model):
    recs = [json.loads(f.read_text()) for f in (src / "runs" / model).glob("seed*.json")]
    return sorted((r for r in recs if r["status"] in SCORED), key=lambda r: r["k"])


def chi_t(src, model):
    """chi(t) = tau * sum_{n < t/tau} G_x(n tau), one row per scored rollout."""
    rows, tau = [], None
    for f in (src / "response_curves" / model).glob("seed*.json"):
        d = json.loads(f.read_text())
        if d["status"] in SCORED:
            tau = d["tau"]
            rows.append(tau * np.concatenate([[0.0], np.cumsum(d["G"]["x"])])[:-1])
    return np.array(rows), tau


def matched_groups(rec, ref):
    """Leading eigenvalue groups of one rollout, matched to the reference by |d freq| (pairs) or |d Re| (real)."""
    out = {}
    for kind in ("real", "pair"):
        ri = [i for i, p in enumerate(ref) if p["kind"] == kind]
        g = [x for x in rec["instrument"]["leading_groups"] if x["kind"] == kind]
        if not g:
            continue
        key = "re" if kind == "real" else "freq"
        cost = np.array([[abs(ref[i][key] - x[key]) for x in g] for i in ri])
        for a, b in zip(*linear_sum_assignment(cost)):
            out[ri[a]] = (g[b]["re"], g[b]["freq"])
    return out


def main(src):
    metrics = json.loads((src / "camera_ready_metrics.json").read_text())
    ref = runs(src, "true")[0]["mode_matching"]["per_mode"]
    band = metrics["bands"]["primary"]
    out = dict(
        source=dict(config_hash=metrics["config_hash"], quantiles=Q),
        parameters={k: metrics["parameters"][k] for k in ("sigma", "rho", "beta", "noise_amp", "dt_raw", "tau", "T_tu", "k_max")},
        chi0_band=dict(lo=band["lo"], hi=band["hi"], n=band["n"]),
        reference_modes=[dict(kind=p["kind"], re=p["re"], freq=p["freq"]) for p in ref],
        models={},
    )
    for key, label in MODELS.items():
        recs = runs(src, key)
        C, tau = chi_t(src, key)
        G = [matched_groups(r, ref) for r in recs]
        modes = []
        for i in range(len(ref)):
            v = np.array([g[i] for g in G if i in g])
            lo, md, hi = np.percentile(v, [Q[0], 50, Q[1]], axis=0)
            modes.append(dict(re=md[0], freq=md[1], re_q=[lo[0], hi[0]], n=len(v)))
        passed = np.array([[m["passed"] for m in r["mode_matching"]["per_mode"]] for r in recs])
        f = {**metrics["models"], **metrics["diagnostic"]}[key]["final"]["flags"]
        out["models"][key] = dict(
            label=label,
            n=len(recs),
            flag_rate=dict(invariant=f["rate_inv"], chi0=f["rate_chi"], slow=f["rate_slow"], oscillatory=f["rate_osc"]),
            chi0=[r["instrument"]["chi0_closed_form"] for r in recs],
            chi_t=dict(tau=tau, median=np.median(C, 0).tolist(), q_lo=np.percentile(C, Q[0], 0).tolist(),
                       q_hi=np.percentile(C, Q[1], 0).tolist()),
            modes=modes,
            mode_pass_fraction=passed.mean(0).tolist(),
        )
    dst = Path(__file__).resolve().parents[1] / "data" / "summary.json"
    dst.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {dst} ({dst.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
