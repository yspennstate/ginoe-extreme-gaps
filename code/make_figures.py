"""Paper figures: (a) Gumbel collapse of the centred largest gap; (b) exponential
collapse of the refined smallest-gap statistic. Writes ../collapses.pdf.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pfaffian_bulk import RHO, THETA_PRED
from collapse_tests import rho2_cum

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CB = 0.06257897  # bulk constant c_b of FitzGerald, Tribe and Zaboronski

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
})


def n_ladder():
    Ns = []
    for N in [64, 128, 256, 512, 1024, 2048, 4096, 8192]:
        if os.path.exists(os.path.join(DATA, f"extremes_N{N}.npz")):
            Ns.append(N)
    return Ns


def main():
    Ns = n_ladder()
    cmap = plt.cm.Blues
    shades = {N: cmap(0.35 + 0.6 * i / max(1, len(Ns) - 1)) for i, N in enumerate(Ns)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.75))

    # (a) largest gap: empirical CDF of x = theta G - log(2 sqrtN theta e^{cb})
    xs = np.linspace(-3.2, 5.5, 400)
    for N in Ns:
        g = np.load(os.path.join(DATA, f"extremes_N{N}.npz"))["gmax"]
        x = THETA_PRED * g - np.log(2 * np.sqrt(N) * THETA_PRED) - CB
        xe = np.sort(x)
        ax1.plot(xe, np.arange(1, xe.size + 1) / xe.size, lw=1.0,
                 color=shades[N], label=f"$N=2^{{{int(np.log2(N))}}}$")
    ax1.plot(xs, np.exp(-np.exp(-xs)), "k--", lw=1.3)
    ax1.text(2.6, 0.80, r"$e^{-e^{-x}}$")
    ax1.set_xlabel(r"$\theta\,G_N-\frac{1}{2}\log N-\log(2\theta)-c_b$")
    ax1.set_ylabel("cumulative probability")
    ax1.set_xlim(-3.2, 5.5)
    ax1.set_ylim(0, 1)
    ax1.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.4)

    # (b) smallest gap: survival of y = 2 sqrtN int_0^{gmin} rho2, log scale
    for N in Ns:
        g = np.load(os.path.join(DATA, f"extremes_N{N}.npz"))["gmin"]
        y = np.sort(2.0 * np.sqrt(N) * rho2_cum(g))
        surv = 1.0 - np.arange(1, y.size + 1) / (y.size + 1.0)
        keep = surv > 2.0 / y.size
        ax2.semilogy(y[keep], surv[keep], lw=1.0, color=shades[N])
    yy = np.linspace(0, 7, 100)
    ax2.semilogy(yy, np.exp(-yy), "k--", lw=1.3)
    ax2.text(5.35, 2.3e-3, r"$e^{-y}$")
    ax2.set_xlabel(r"$y = 2\sqrt{N}\int_0^{g_{\min}}\rho_2(u)\,du$")
    ax2.set_ylabel("survival probability")
    ax2.set_xlim(0, 7)
    ax2.set_ylim(1e-4, 1)

    fig.tight_layout(pad=0.4)
    out = os.path.join(OUT, "collapses.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.join(DATA, "collapses.png"), dpi=170, bbox_inches="tight")
    print("wrote", out, "with N =", Ns)


if __name__ == "__main__":
    main()
