"""Analyze GinOE MC data: validate kernel predictions and extract extreme-gap laws.

Usage: python analyze_mc.py [--N 256] [--all]
"""
import argparse
import os
import numpy as np
from scipy.special import zeta
from pfaffian_bulk import RHO, rho2, THETA_PRED

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load(N):
    z = np.load(os.path.join(DATA, f"ginoe_N{N}.npz"))
    ev, ct = z["evals"], z["counts"]
    idx = np.concatenate([[0], np.cumsum(ct)])
    return [ev[idx[i]:idx[i + 1]] for i in range(len(ct))], ct


def density_check(samples, N):
    allev = np.concatenate(samples)
    sN = np.sqrt(N)
    for lo, hi in [(-0.5, 0.5), (-0.25, 0.25), (0.6, 0.8)]:
        mask = (allev >= lo * sN) & (allev <= hi * sN)
        dens = mask.sum() / len(samples) / ((hi - lo) * sN)
        print(f"  density on [{lo},{hi}]*sqrtN: {dens:.6f}  (rho={RHO:.6f})")


def rho2_check(samples, N, umax=6.0, nbins=120):
    sN = np.sqrt(N)
    W = 0.8 * sN  # LEFT point in [-W, W]; partner from the full spectrum (no clipping)
    bins = np.linspace(0, umax, nbins + 1)
    cnt = np.zeros(nbins)
    tot_len = 0.0
    for re in samples:
        tot_len += 2 * W
        if re.size < 2:
            continue
        difs = []
        for i in range(re.size):
            if re[i] < -W or re[i] > W:
                continue
            for j in range(i + 1, re.size):
                d = re[j] - re[i]
                if d > umax:
                    break
                difs.append(d)
        if difs:
            cnt += np.histogram(difs, bins=bins)[0]
    du = bins[1] - bins[0]
    emp = cnt / tot_len / du  # pairs per unit length per unit separation
    mid = 0.5 * (bins[1:] + bins[:-1])
    print("  u     rho2_emp    rho2_exact   ratio")
    for k in range(0, nbins, max(1, nbins // 15)):
        ex = rho2(mid[k])
        print(f"  {mid[k]:5.2f}  {emp[k]:.6f}  {ex:.6f}   {emp[k]/ex if ex>0 else np.nan:.4f}")
    # small-u slope
    smal = mid < 0.5
    slope = np.sum(emp[smal] * mid[smal]) / np.sum(mid[smal] ** 2)
    print(f"  small-u slope c2_hat = {slope:.5f}   (c2 = rho/2 = {RHO/2:.5f})")


def empty_interval_check(samples, N, svals=(1, 2, 3, 4, 5, 6, 7, 8)):
    sN = np.sqrt(N)
    W = 0.75 * sN
    try:
        ss, logs = np.load(os.path.join(DATA, "pfaffian_logF.npy"))
        Fpf = dict(zip(ss, np.exp(logs)))
    except Exception:
        Fpf = {}
    print("  s    F_emp        F_pfaffian   ratio")
    for s in svals:
        hits = 0
        tot = 0
        for re in samples:
            starts = np.arange(-W, W - s, s / 2.0)
            tot += starts.size
            if re.size == 0:
                hits += starts.size
                continue
            k = np.searchsorted(re, starts)
            nxt = np.where(k < re.size, re[np.minimum(k, re.size - 1)], np.inf)
            hits += int(np.sum(nxt >= starts + s))
        Fe = hits / tot
        Fp = Fpf.get(float(s), np.nan)
        print(f"  {s}    {Fe:.6f}   {Fp:.6f}   {Fe/Fp if Fp==Fp and Fp>0 else np.nan:.4f}")


def extremes(samples, N, bulk_frac=1.0):
    """Per-sample smallest and largest gap; bulk_frac<1 restricts window."""
    sN = np.sqrt(N)
    gmin, gmax, locmax = [], [], []
    for re in samples:
        b = re[np.abs(re) <= bulk_frac * sN] if bulk_frac < 1.0 else re
        if b.size < 2:
            continue
        d = np.diff(b)
        gmin.append(d.min())
        i = d.argmax()
        gmax.append(d[i])
        locmax.append((b[i] + b[i + 1]) / 2.0 / sN)
    return np.array(gmin), np.array(gmax), np.array(locmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    N = args.N
    samples, ct = load(N)
    print(f"N={N}: {len(samples)} samples, mean #real = {ct.mean():.4f}, "
          f"sqrt(2N/pi) = {np.sqrt(2*N/np.pi):.4f}")
    density_check(samples, N)
    if args.full:
        rho2_check(samples, N)
        empty_interval_check(samples, N)
    gmin, gmax, locmax = extremes(samples, N)
    n14 = N ** 0.25
    print(f"  g_min: mean*N^1/4 = {gmin.mean()*n14:.4f}, med*N^1/4 = {np.median(gmin)*n14:.4f}")
    print(f"  g_max: mean = {gmax.mean():.4f}, med = {np.median(gmax):.4f}, "
          f"theta*med - log(2 sqrtN theta) = {THETA_PRED*np.median(gmax) - np.log(2*np.sqrt(N)*THETA_PRED):.4f}")
    print(f"  argmax gap |loc|>0.9: {np.mean(np.abs(locmax) > 0.9):.4f}")
    np.savez(os.path.join(DATA, f"extremes_N{N}.npz"), gmin=gmin, gmax=gmax, locmax=locmax)


if __name__ == "__main__":
    main()
