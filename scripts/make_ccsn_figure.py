"""Produce Fig. 4 of the paper: the relative calibration recovered from core-collapse supernova injections.

Plots the ET2/ET1 relative calibration (amplitude ratio minus one, and phase difference)
against frequency for one noise realization at two distances: the 90% prior band, the 90%
posterior band, the posterior median and the injected truth. The ratios are recomputed
from the archived posterior samples of the calibration spline knots (ccsn/grid/*.npz).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import jax
from nullcal.calibration import calibration_factor

jax.config.update("jax_enable_x64", True)

# Calibration model of the injections and of the analysis (Appendix D).
F_MIN, F_MAX = 20.0, 2000.0
N_KNOTS = 10
KNOTS = np.geomspace(F_MIN, F_MAX, N_KNOTS)
AMP_SIGMA = 0.1
PHASE_SIGMA = 0.1  # rad


def cal_factor(frequencies, amplitude, phase):
    """Calibration factor broadcast over the leading axes of (..., K) knot arrays."""
    amplitude = np.asarray(amplitude)
    phase = np.asarray(phase)
    fn = lambda a, p: calibration_factor(frequencies, KNOTS, a, p)  # noqa: E731
    for _ in range(amplitude.ndim - 1):
        fn = jax.vmap(fn)
    return np.asarray(fn(amplitude, phase))

REPO = Path(__file__).resolve().parents[1]
STYLE = REPO / "paper.style"
FREQS = np.geomspace(F_MIN, F_MAX, 200)


def relative(amplitude, phase):
    """ET2/ET1 amplitude ratio minus one and phase difference for knot arrays (..., 3, K)."""
    C = cal_factor(FREQS, amplitude, phase)
    r = C[..., 1, :] / C[..., 0, :]
    return np.abs(r) - 1, np.angle(r)


def band(x):
    return np.quantile(x, [0.05, 0.5, 0.95], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        type=Path,
        default=REPO / "data" / "null-stream-self-calibration-data-products" / "ccsn" / "grid",
        help="Directory of the supernova run records and posterior samples.",
    )
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--distances", type=float, nargs=2, default=(1.0, 5.0))
    ap.add_argument(
        "--output", type=Path, default=REPO / "figures" / "ccsn_relative_calibration.pdf"
    )
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    prior_amp = rng.normal(0, AMP_SIGMA, (4000, 3, N_KNOTS))
    prior_phase = rng.normal(0, PHASE_SIGMA, (4000, 3, N_KNOTS))
    prior = [band(x) for x in relative(prior_amp, prior_phase)]

    matplotlib.style.use(STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(3.375, 3.0), sharex=True, sharey="row")
    for col, d in enumerate(a.distances):
        stem = f"lwa-d{d:g}-s{a.seed}"
        s = np.load(a.results / f"{stem}.npz")
        rec = json.loads((a.results / f"{stem}.json").read_text())
        post = [band(x) for x in relative(s["amplitude"], s["phase"])]
        truth = relative(s["true_amplitude"], s["true_phase"])
        for row, (pr, po, tr) in enumerate(zip(prior, post, truth, strict=True)):
            ax = axes[row, col]
            ax.fill_between(
                FREQS, pr[0], pr[2], color="0.85", lw=0, label=r"prior 90\%"
            )
            ax.fill_between(
                FREQS,
                po[0],
                po[2],
                color="C0",
                alpha=0.5,
                lw=0,
                label=r"posterior 90\%",
            )
            ax.plot(FREQS, po[1], color="C0", lw=0.8)
            ax.plot(FREQS, tr, color="k", ls="--", lw=0.8, label="injected")
            ax.set_xscale("log")
            ax.set_xlim(F_MIN, F_MAX)
        snr = rec["diagnostics"]["network_snr"]
        axes[0, col].set_title(f"{d:g} kpc, network SNR {snr:.0f}", fontsize=7)
        axes[1, col].set_xlabel("Frequency [Hz]")
    axes[0, 0].set_ylabel(r"$|C_2/C_1| - 1$")
    axes[1, 0].set_ylabel(r"$\arg(C_2/C_1)$ [rad]")
    axes[0, 0].legend(fontsize=5, loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
