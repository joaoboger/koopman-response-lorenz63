"""The README figures, from data/summary.json and data/showcase_trajectories.npz.

    python figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
plt.style.use(HERE / "style.mplstyle")

STYLE = {  # Okabe-Ito colours; NSDE shares the NODE hue and is told apart by line style and marker
    "true": dict(c="#4D4D4D", ls="-", mk="o"),
    "sindy_full": dict(c="#0072B2", ls="-", mk="s"),
    "mlp_drift": dict(c="#CC79A7", ls=(0, (1, 1.5)), mk="P"),
    "mlp_flow": dict(c="#E69F00", ls="-.", mk="D"),
    "rc_flowmap": dict(c="#D55E00", ls=(0, (5, 2)), mk="^"),
    "node": dict(c="#009E73", ls="-", mk="o"),
    "nsde": dict(c="#009E73", ls="--", mk="v"),
}
SURROGATES = ["sindy_full", "mlp_drift", "mlp_flow", "rc_flowmap", "node", "nsde"]
BAND, TRUTH_RANGE, REF = "#dde8f3", "#d4d4d4", "#56B4E9"

S = json.loads((DATA / "summary.json").read_text())
M = S["models"]


def pct(share):
    return int(100 * share + 0.5)  # half up, as in the paper (74/80 is 93%)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)
    print(f"figures/{name}.png")


def attractors():
    z = np.load(DATA / "showcase_trajectories.npz")
    edges = (np.linspace(-22, 22, 181), np.linspace(0, 52, 161))
    H = {k: np.histogram2d(z[k][:, 0], z[k][:, 2], bins=edges, density=True)[0].T for k in STYLE}
    norm = LogNorm(vmin=H["true"][H["true"] > 0].min(), vmax=H["true"].max())
    fig = plt.figure(figsize=(13, 5.2))
    grid = fig.add_gridspec(2, 5, width_ratios=[2, 1, 1, 1, 0.0001], wspace=0.06, hspace=0.12)
    axes = [fig.add_subplot(grid[:, 0])] + [fig.add_subplot(grid[i, j]) for i in range(2) for j in (1, 2, 3)]
    for ax, k in zip(axes, STYLE):
        ax.pcolormesh(*edges, np.where(H[k] > 0, H[k], np.nan), cmap="inferno", norm=norm, rasterized=True)
        ax.set_facecolor("black")
        ax.set(xticks=[], yticks=[], xlim=edges[0][[0, -1]], ylim=edges[1][[0, -1]])
        for s in ax.spines.values():
            s.set_visible(False)
        big = k == "true"
        ax.text(0.04 if big else 0.05, 0.95, M[k]["label"], transform=ax.transAxes, va="top", color="white",
                fontsize=20 if big else 15)
    axes[0].text(0.04, 0.04, r"$x$--$z$ plane, $10^4$ time units", transform=axes[0].transAxes, color="#bbbbbb", fontsize=13)
    save(fig, "attractors")


def response():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.42))
    band = S["chi0_band"]
    T = M["true"]["chi_t"]
    t = T["tau"] * np.arange(len(T["median"]))
    a.axhspan(band["lo"], band["hi"], color=BAND, lw=0)
    a.fill_between(t, T["q_lo"], T["q_hi"], color=TRUTH_RANGE, lw=0)
    for k in STYLE:
        st = STYLE[k]
        a.plot(t, M[k]["chi_t"]["median"], color=st["c"], ls=st["ls"], lw=2.6 if k == "true" else 2, label=M[k]["label"])
    a.text(19.6, band["hi"] + 0.006, r"truth $\chi(0)$ band", ha="right", va="bottom", color="#6b8db5", fontsize=13)
    a.set(xlim=(0, 20), ylim=(0, 0.55), xticks=[0, 5, 10, 15, 20], xlabel=r"time $t$", ylabel=r"$\chi(t) = \int_0^t G_x(s)\,ds$")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=7, handlelength=2.4, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.1))

    rng = np.random.default_rng(0)
    order = ["true"] + SURROGATES
    lo, hi = -0.15, 1.0
    right = blended_transform_factory(b.transAxes, b.transData)
    b.axvspan(band["lo"], band["hi"], color=BAND, lw=0)
    for i, k in enumerate(order):
        st, c0 = STYLE[k], np.array(M[k]["chi0"])
        y = i + rng.uniform(-0.22, 0.22, c0.size)
        for sel, mk, x in ((c0 < lo, "<", lo), (c0 > hi, ">", hi), ((c0 >= lo) & (c0 <= hi), st["mk"], c0)):
            b.scatter(np.broadcast_to(x, c0.shape)[sel], y[sel], s=22, marker=mk, facecolor="none", edgecolor=st["c"],
                      lw=1.0, alpha=0.8, clip_on=False)
        b.plot([np.median(c0)] * 2, [i - 0.34, i + 0.34], color=st["c"], lw=3, solid_capstyle="butt")
        out = np.mean((c0 < band["lo"]) | (c0 > band["hi"]))
        b.text(1.04, i, rf"{pct(out)}\%", transform=right, va="center", fontsize=14, color="#444")
    b.text(1.04, -0.9, "outside\nband", transform=right, va="center", fontsize=12, color="#666", linespacing=1.0)
    b.set_yticks(range(len(order)), [M[k]["label"] for k in order])
    b.set(ylim=(len(order) - 0.5, -1.3), xlim=(lo, hi), xticks=[0, 0.25, 0.5, 0.75, 1], xticklabels=["0", "0.25", "0.5", "0.75", "1"], xlabel=r"static susceptibility $\chi(0)$")
    b.tick_params(axis="y", length=0, pad=16)
    b.spines["left"].set_visible(False)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.02, 1.04, rf"\textbf{{({letter})}}", transform=ax.transAxes, fontsize=16, ha="right")
    save(fig, "response")


def resonances():
    ref = S["reference_modes"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.22, wspace=0.08))
    for ax, k in zip(axes.flat, SURROGATES):
        st = STYLE[k]
        ax.axhspan(-1.3, 1.3, color="#f3ecd2", lw=0)
        for p, q in zip(ref, M["true"]["modes"]):
            y = 0 if p["kind"] == "real" else p["freq"]
            ax.plot(q["re_q"], [y, y], color=TRUTH_RANGE, lw=7, solid_capstyle="round", zorder=1)
        for j, (p, q) in enumerate(zip(ref, M[k]["modes"])):
            y = (0.55 if j == 1 else -0.55) if p["kind"] == "real" else q["freq"]
            ax.plot(q["re_q"], [y, y], color=st["c"], lw=1.3, zorder=3)
            ax.plot(q["re"], y, marker=st["mk"], mfc="white", mec=st["c"], mew=1.8, ms=9, ls="", zorder=4)
        ax.scatter([p["re"] for p in ref], [0 if p["kind"] == "real" else p["freq"] for p in ref], s=180, marker="*",
                   facecolor=REF, edgecolor="black", lw=0.6, zorder=5)
        ax.set_title(M[k]["label"], color=st["c"], fontsize=17, pad=6)
        ax.set(xlim=(-1.05, 0), ylim=(-2, 21), xticks=[-1, -0.5, 0], xticklabels=["$-1$", "$-0.5$", "$0$"])
    axes[0, 0].text(-1.0, 2.0, "slow, real", fontsize=12, color="#8a7a3a")
    for ax in axes[1]:
        ax.set_xlabel(r"decay rate $\mathrm{Re}\,\lambda$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"frequency $\mathrm{Im}\,\lambda$")
    h = [plt.Line2D([], [], ls="", marker="*", ms=14, mfc=REF, mec="black", label="truth (reference)"),
         plt.Line2D([], [], color=TRUTH_RANGE, lw=7, label=r"truth, 5--95\% over realizations"),
         plt.Line2D([], [], color="#555", marker="o", mfc="white", mew=1.8, ms=9, lw=1.3, label=r"model, median and 5--95\%")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    save(fig, "resonances")


def wilson(share, n, z=1.96):
    """95% Wilson interval of a binomial share."""
    c = (share + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def verdict():
    tests = [("invariant", "invariant\nstatistics"), ("chi0", r"static" "\n" r"susceptibility $\chi(0)$"),
             ("slow", "slow\nmodes"), ("oscillatory", "oscillatory\nmodes")]
    order = ["true"] + SURROGATES
    x = np.arange(len(tests))
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, k in enumerate(order):
        c, ls, mk = STYLE[k]["c"], STYLE[k]["ls"], STYLE[k]["mk"]
        n = M[k]["n"]
        p = np.array([1 - M[k]["flag_rate"][t] for t, _ in tests])
        lo, hi = wilson(p, n)
        xs = x + (i - 3) * 0.045  # side by side, so intervals do not overlap
        ax.errorbar(xs, p, yerr=[p - lo, hi - p], color=c, ls=ls, marker=mk, ms=9, mfc="white", mew=1.8, capsize=0,
                    elinewidth=1.1, lw=3 if k == "true" else 1.8, zorder=3 if k == "true" else 2,
                    label=rf"{M[k]['label']} \small{{($n={n}$)}}")
    ax.set_xticks(x, [lab for _, lab in tests])
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set(xlim=(-0.35, len(tests) - 0.65), ylim=(-0.03, 1.03), ylabel="share of rollouts passing",
           yticks=[0, 0.25, 0.5, 0.75, 1], yticklabels=["0", r"25\%", r"50\%", r"75\%", r"100\%"])
    ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.6)
    save(fig, "verdict")


def spin():
    from matplotlib.animation import FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    x = np.load(DATA / "showcase_trajectories.npz")["true_fine"][:4001]  # dt = 0.01, smooth enough to draw as a line
    v = np.linalg.norm(np.diff(x, axis=0), axis=1)
    bg = "#0b0d17"
    with plt.rc_context({"text.usetex": False}):
        fig = plt.figure(figsize=(5, 5), facecolor=bg)
        ax = fig.add_axes([0, 0, 1, 1], projection="3d", facecolor=bg)
        lines = Line3DCollection(np.stack([x[:-1], x[1:]], axis=1), cmap="inferno", lw=0.9, alpha=0.95)
        lines.set_array(v)
        lines.set_clim(*np.percentile(v, [2, 98]))
        ax.add_collection(lines)
        ax.set(xlim=(x[:, 0].min(), x[:, 0].max()), ylim=(x[:, 1].min(), x[:, 1].max()), zlim=(x[:, 2].min(), x[:, 2].max()))
        ax.set_box_aspect((1, 1, 1.05), zoom=1.2)
        ax.set_axis_off()
        anim = FuncAnimation(fig, lambda k: ax.view_init(elev=16, azim=-60 + 4 * k), frames=90)
        anim.save(HERE / "lorenz63.gif", writer=PillowWriter(fps=18), dpi=90, savefig_kwargs=dict(facecolor=bg))
    plt.close(fig)
    print("figures/lorenz63.gif")


if __name__ == "__main__":
    attractors()
    response()
    resonances()
    verdict()
    spin()
