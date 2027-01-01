"""Compare the samples with the limit laws across N.

Largest gap:  theta*G_N - log(2 sqrt(N) theta C) => Gumbel  (C measured from Fredholm)
Smallest gap: P(N^{1/4} g_min > x) -> exp(-c2 x^2), c2 = 1/(2 sqrt(2pi))

Also back out C from each N via the Gumbel median as a cross-check.
"""
import os
import numpy as np
from scipy import stats
from scipy.integrate import quad
from pfaffian_bulk import RHO, THETA_PRED, rho2

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
C2 = RHO / 2.0
EULER = 0.5772156649015329


def rho2_cum(eps_arr):
    """int_0^eps rho2(u) du, vectorized via a fine grid + cumtrapz."""
    grid = np.linspace(0, max(eps_arr.max(), 1e-9), 4000)
    vals = np.concatenate([[0.0], rho2(grid[1:])])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (vals[1:] + vals[:-1]) * np.diff(grid))])
    return np.interp(eps_arr, grid, cum)


def gumbel_stats(gmax, N, C):
    x = THETA_PRED * gmax - np.log(2.0 * np.sqrt(N) * THETA_PRED * C)
    # Gumbel: mean = gamma, var = pi^2/6, median = -log log 2
    ks = stats.kstest(x, lambda t: np.exp(-np.exp(-t)))
    return x.mean(), x.var(), np.median(x), ks.statistic, ks.pvalue


def weibull_stats(gmin, N):
    y = C2 * (N ** 0.25 * gmin) ** 2  # should be Exp(1)
    ks = stats.kstest(y, "expon")
    return y.mean(), y.var(), np.median(y), ks.statistic, ks.pvalue


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, required=True, help="bulk gap prefactor from Fredholm")
    ap.add_argument("--Ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    args = ap.parse_args()
    C = args.C
    print(f"theta={THETA_PRED:.7f}, C={C}, c2={C2:.7f}")
    nbar = {}
    for N in args.Ns:
        f = os.path.join(DATA, f"ginoe_N{N}.npz")
        if os.path.exists(f):
            nbar[N] = float(np.load(f)["counts"].mean())
    print("\nLargest gap: x = theta G - log(2 sqrtN theta C); Gumbel(mean .5772, var 1.6449, med .3665)")
    print("  N      nsamp   mean     var      median   KS      C_hat    C_hat_nbar")
    for N in args.Ns:
        f = os.path.join(DATA, f"extremes_N{N}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        gmax, gmin = z["gmax"], z["gmin"]
        m, v, med, ks, pv = gumbel_stats(gmax, N, C)
        # median: theta G_med - log(L theta C) = -log log 2 => C_hat = e^{theta G_med} log2/(L theta)
        C_hat = np.exp(THETA_PRED * np.median(gmax)) * np.log(2.0) / (
            2.0 * np.sqrt(N) * THETA_PRED)
        L_eff = nbar.get(N, np.nan) / RHO  # effective length from the measured count
        C_hat2 = np.exp(THETA_PRED * np.median(gmax)) * np.log(2.0) / (L_eff * THETA_PRED)
        print(f"  {N:5d}  {gmax.size:6d}  {m:+.4f}  {v:.4f}   {med:+.4f}  {ks:.4f}  "
              f"{C_hat:.4f}   {C_hat2:.4f}")
    # independent theta from cross-N growth of the median (no Fredholm input):
    Ns_ok = [N for N in args.Ns if os.path.exists(os.path.join(DATA, f"extremes_N{N}.npz"))]
    if len(Ns_ok) >= 3:
        meds = [np.median(np.load(os.path.join(DATA, f"extremes_N{N}.npz"))["gmax"]) for N in Ns_ok]
        A = np.vstack([np.log(np.sqrt(Ns_ok)), np.ones(len(Ns_ok))]).T
        coef, res, *_ = np.linalg.lstsq(A, np.array(meds), rcond=None)
        print(f"  cross-N: median G ~ a log sqrtN + b: a = {coef[0]:.4f} => theta_MC = 1/a = "
              f"{1.0/coef[0]:.5f}  (pred {THETA_PRED:.5f})")
    print("\nSmallest gap: y1 = c2 (N^{1/4} g_min)^2 ~ Exp(1); y2 = 2 sqrtN int_0^g rho2 (finite-N refined)")
    print("  N      nsamp   mean_y1  med_y1   KS_y1   | mean_y2  med_y2   KS_y2")
    for N in args.Ns:
        f = os.path.join(DATA, f"extremes_N{N}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        gmin = z["gmin"]
        m, v, med, ks, pv = weibull_stats(gmin, N)
        y2 = 2.0 * np.sqrt(N) * rho2_cum(gmin)
        ks2 = stats.kstest(y2, "expon")
        print(f"  {N:5d}  {gmin.size:6d}  {m:.4f}   {med:.4f}   {ks:.4f} | "
              f"{y2.mean():.4f}   {np.median(y2):.4f}   {ks2.statistic:.4f}")


if __name__ == "__main__":
    main()
