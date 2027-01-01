"""Bulk real-real point process of GinOE: exact rho_2 and Fredholm-Pfaffian gap
probability F(s) = P(no real eigenvalue in an interval of length s), in the
normalization where the bulk density is rho = 1/sqrt(2 pi) (unscaled matrix,
N(0,1) entries; real eigenvalues live on [-sqrt(N), sqrt(N)]).

Kernel:
  S(x,y)  = rho * exp(-(x-y)^2/2)
  DS(x,y) = rho * (x-y) * exp(-(x-y)^2/2)          (antisymmetric)
  IS(x,y) = rho * int_0^{x-y} e^{-t^2/2} dt - (1/2) sgn(x-y)   (antisymmetric)
K(x,y) = [[DS, S],[-S, IS]];  rho_k = Pf[K(x_i,x_j)];  F(s)^2 = det(I - J^{-1}K).

J^{-1}K(x,y) = [[S(y,x), -IS(x,y)], [DS(x,y), S(x,y)]].
"""
import os

import numpy as np
from scipy.special import erf, zeta

RHO = 1.0 / np.sqrt(2.0 * np.pi)
THETA_PRED = zeta(1.5) / (2.0 * np.sqrt(2.0 * np.pi))  # tail rate of F(s)


def rho2(u):
    """Exact bulk real-real two-point function rho_2(0, u), u != 0."""
    u = np.abs(np.asarray(u, dtype=float))
    Iu = np.sqrt(np.pi / 2.0) * erf(u / np.sqrt(2.0))  # int_0^u e^{-t^2/2} dt
    return RHO**2 * (1.0 - np.exp(-(u**2))) + RHO * u * np.exp(-(u**2) / 2.0) * (
        0.5 - RHO * Iu
    )


def _blocks(x):
    d = x[:, None] - x[None, :]
    g = np.exp(-(d**2) / 2.0)
    S = RHO * g
    DS = RHO * d * g
    Iu = np.sqrt(np.pi / 2.0) * erf(d / np.sqrt(2.0))
    IS = RHO * Iu - 0.5 * np.sign(d)
    return S, DS, IS


def gap_F(s, m=400, method="slogdet"):
    """F(s) via midpoint discretization of det(I - J^{-1}K) on [0,s]."""
    if s == 0.0:
        return 1.0, 0.0
    h = s / m
    x = (np.arange(m) + 0.5) * h
    S, DS, IS = _blocks(x)
    # 2x2 block structure of T = J^{-1} K, entries scaled by h
    T = np.empty((2 * m, 2 * m))
    T[0::2, 0::2] = S.T * h
    T[0::2, 1::2] = -IS * h
    T[1::2, 0::2] = DS * h
    T[1::2, 1::2] = S * h
    A = np.eye(2 * m) - T
    if method == "eig":
        lam = np.linalg.eigvals(A)
        logdet = np.sum(np.log(lam)).real
    else:
        sign, logdet = np.linalg.slogdet(A)
        assert sign > 0, (s, sign)
    return np.exp(0.5 * logdet), 0.5 * logdet


def gap_F_richardson(s, m0=200):
    """Richardson-extrapolated log F(s) from m0, 2m0, 4m0 (midpoint ~ h^2)."""
    l1 = gap_F(s, m0)[1]
    l2 = gap_F(s, 2 * m0)[1]
    l4 = gap_F(s, 4 * m0)[1]
    r2 = (4 * l2 - l1) / 3.0
    r4 = (4 * l4 - l2) / 3.0
    r = (16 * r4 - r2) / 15.0
    return r, abs(r4 - r2)


def main():
    print(f"rho = {RHO:.10f}, predicted theta = zeta(3/2)/(2 sqrt(2pi)) = {THETA_PRED:.10f}")
    print(f"c2 = rho/2 = {RHO/2:.10f}  (rho2(u)/u -> c2 check: ", end="")
    for u in [1e-3, 1e-4, 1e-5]:
        print(f"{rho2(u)/u:.8f}", end=" ")
    print(")")

    # small-s series check: F(s) = 1 - rho s + (1/2)!!int rho2 + O(s^4-ish)
    from scipy.integrate import dblquad
    for s in [0.1, 0.3]:
        I2, _ = dblquad(lambda y, x: rho2(y - x), 0, s, 0, s, epsabs=1e-12)
        series = 1 - RHO * s + 0.5 * I2
        F, _ = gap_F(s, 400)
        print(f"s={s}: F={F:.10f}  series(2 terms)={series:.10f}  diff={F-series:.2e}")

    print("\n   s      log F(s)      err_est     theta_loc      C(s)=F e^{theta_pred s}")
    ss = np.arange(1.0, 26.0 + 1e-9, 1.0)
    logs = []
    for s in ss:
        lf, err = gap_F_richardson(s, 200)
        logs.append(lf)
        print(f"{s:5.1f}  {lf:+.8f}  {err:.1e}", end="")
        if len(logs) >= 3:
            th = -(logs[-1] - logs[-3]) / 2.0
            print(f"  {th:.8f}", end="")
        else:
            print("             ", end="")
        print(f"   {np.exp(lf + THETA_PRED * s):.8f}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "pfaffian_logF.npy"), np.array([ss, logs]))


if __name__ == "__main__":
    main()
