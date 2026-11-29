# Does a learned simulator respond to forcing like the real system?

<img src="figures/lorenz63.gif" width="230" align="right" alt="The stochastic Lorenz-63 attractor, rotating">

Code and results for **A Response Theory Probe for Learned Stochastic AI Simulators, Tested on Lorenz-63**, presented as a poster at the NeurIPS 2026 Workshop on AI for Stochastic Dynamics ([arXiv:2610.06798](https://arxiv.org/abs/2610.06798)).

Learned simulators of chaotic and stochastic systems are judged on forecast skill and on long-run statistics. Neither tells you how the model responds when you push it, and a push is exactly what projection and attribution studies apply. Linear response theory lets you test this directly: the response to a small forcing follows from the unperturbed dynamics, through the eigenvalues and eigenfunctions of the Koopman generator. We turn that into a calibrated test and run it on six learned simulators of stochastic Lorenz-63.

<br clear="right">

## The attractor is not enough

<p align="center"><img src="figures/attractors.png" width="100%" alt="Density of one rollout per model in the x-z plane"></p>

*Where one rollout of each model spends its time, in the $x$–$z$ plane (log density, the truth's colour scale).*

The system is the Itô SDE $dx = F(x)dt + \varsigma dW$ with the Lorenz-63 drift ($\sigma=10$, $\rho=28$, $\beta=8/3$) and noise $\varsigma = 2$. The simulators are SINDy, a multilayer perceptron fitted to the drift (MLP-drift) or to the next state (MLP-flow), a reservoir computer, a neural ODE and a neural SDE. All are trained on segments of the same true trajectory. Four of the six reproduce the butterfly. The question is whether they also respond like it.

## The probe

We force the $x$ equation with a small constant $\varepsilon$ and watch $\langle x \rangle$. Linear response theory gives the shift through the Green's function $G_x$, and a Koopman eigen-expansion gives $G_x$ from unperturbed data:

```math
\delta\langle x\rangle(t) = \varepsilon \int_0^t G_x(s)\,ds,
\qquad
G_x(t) = \sum_k c_k\, e^{\lambda_k t},
\qquad
\chi(0) = \int_0^\infty G_x(t)\,dt .
```

The $\lambda_k$ are the stochastic Ruelle–Pollicott resonances. We estimate them, their eigenfunctions and the weights $c_k$ with extended dynamic mode decomposition (EDMD) on one trajectory of $10^4$ time units, sampled at $\tau = 0.1$, with a Fourier dictionary of $9^3 = 729$ functions. Every simulator goes through the same estimator, and each rollout gets four tests:

1. **Invariant statistics.** The $x$ marginal, the autocorrelation of $x$, the rate of switching between lobes and the lobe balance.
2. **Static susceptibility $\chi(0)$.** The long-time response per unit forcing.
3. **Slow modes.** The overlap of the two slow, real eigenfunctions with the truth's.
4. **Oscillatory modes.** The same for the four leading oscillatory eigenfunctions.

Each threshold comes from independent realizations of the true system, so the truth itself is flagged at a known false-alarm rate.

## $\chi(0)$ misses what the eigenfunctions see

<p align="center"><img src="figures/response.png" width="100%" alt="Accumulated response chi(t) and chi(0) per rollout"></p>

*(a) Accumulated response $\chi(t)$, median over rollouts; grey: 5–95% range of 50 true realizations; blue: the truth's $\chi(0)$ band. (b) $\chi(0)$ of every rollout; bars: medians; arrows: rollouts off the axis.*

SINDy, the reservoir computer and both neural differential equations land inside the $\chi(0)$ band in at least 91% of rollouts. The two MLPs do not. For MLP-drift the curve in (a) is still rising at $t = 20$. The model rarely switches lobes, which gives it a mode with decay rate 0.009 against the truth's 0.29. That mode keeps adding response long after $t = 20$, so its $\chi(0)$ in (b) lies far above where the curve ends. $\chi(0)$ is a weak test for this forcing because 89% of it accrues by $t = 1$, before the slow modes (e-folding times 2.0 and 2.7) have relaxed.

<p align="center"><img src="figures/resonances.png" width="100%" alt="Leading Koopman eigenvalues per model against the truth"></p>

*Leading eigenvalues per model: median and 5–95% range over rollouts. Stars and grey bars: the truth. Slow real modes sit in the shaded strip, drawn apart vertically.*

The reservoir computer places the oscillatory frequencies well but its second slow mode decays too fast. The MLPs shift the oscillatory modes, the fastest pair from frequency 16.7 to about 19. SINDy, whose library contains the true equations, sits on the stars.

## The verdict, rollout by rollout

<p align="center"><img src="figures/verdict.png" width="100%" alt="Share of rollouts passing each test, one line per model"></p>

*Share of rollouts that pass each test, with 95% intervals. The truth line is 50 fresh realizations scored like a model, so it sits one false-alarm rate below 100%.*

The tests disagree, and that is the result. SINDy passes everything at rates consistent with the truth: the probe certifies a correct model, not only rejects wrong ones. Where two lines cross, two tests rank the models in opposite order. The reservoir computer passes $\chi(0)$ in 92% of rollouts and the slow modes in 24%. Of its 78 rollouts, 26 pass all four invariant-statistics checks and the $\chi(0)$ band. Of those 26, 20 fail the slow-mode test, against 3 of the 48 truths that pass the same checks. The neural ODE and SDE show the reverse: they fail the invariant statistics in over 90% of rollouts yet recover the slow modes in three of four. Checking that a simulator reproduces the dynamics behind its response therefore needs a mode-resolved test, and one unperturbed trajectory per model is enough to run it.

## Run it

Python 3.10 or newer:

```bash
git clone https://github.com/joaoboger/koopman-response-lorenz63
cd koopman-response-lorenz63
pip install -e ".[dev]"
```

This installs the probe and its dependencies, including [KoopmanismResponse](https://github.com/niccozagli/KoopmanismResponse) (Zagli et al.), which provides the Fourier EDMD.

- `notebooks/probe_in_five_minutes.ipynb` simulates the truth, runs the probe, fits SINDy and runs the probe on it.
- `python figures/make_figures.py` draws every figure on this page from `data/`. It needs a LaTeX installation.
- `pytest` runs a fast test on the Ornstein–Uhlenbeck process, where every answer is known in closed form. `pytest -m slow` (about 10 minutes, 4 GB of memory) checks that the probe reproduces the paper's records for a true realization and a SINDy rollout: $\chi(0)$, the leading eigenvalues, the mode overlaps and the pass thresholds, to a relative $10^{-8}$.

The paper's full pipeline (over 400 surrogate rollouts and the scoring) ran on a GPU workstation. Its trajectories are not included. `data/summary.json` holds every number the figures use, built from the paper's per-rollout records by `scripts/build_summary.py`.

| Path | Contents |
|---|---|
| `probe/` | Stochastic Lorenz-63, the EDMD probe and the mode-overlap test |
| `notebooks/` | The probe on the truth and on SINDy, end to end |
| `figures/` | `make_figures.py`, the plot style and the figures above |
| `data/` | `summary.json` (per-model results) and one rollout per model |
| `tests/` | Unit tests and the check against the paper |

## Cite

```bibtex
@inproceedings{boger2026response,
  title     = {A Response Theory Probe for Learned Stochastic {AI} Simulators, Tested on {Lorenz-63}},
  author    = {B{\"o}ger, Jo{\~a}o and Driscoll, Simon and Zagli, Niccol{\`o} and Lucarini, Valerio and Camara Pereira, Francisco},
  booktitle = {NeurIPS 2026 Workshop on AI for Stochastic Dynamics},
  year      = {2026},
  eprint    = {2610.06798},
  archivePrefix = {arXiv}
}
```

MIT licence.
