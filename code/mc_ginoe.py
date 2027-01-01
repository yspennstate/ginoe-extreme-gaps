"""Monte Carlo sampler for real eigenvalues of GinOE (N x N iid N(0,1)).

Saves, per N: concatenated sorted real eigenvalues per sample + per-sample counts.
Real eigenvalues from dgeev on a real matrix have imaginary part exactly 0.0
(1x1 blocks of the real Schur form), so no threshold is involved.

Usage: python mc_ginoe.py --wave 1
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import time
import numpy as np
from multiprocessing import Pool

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

WAVES = {
    1: [(64, 200_000), (128, 100_000), (256, 30_000), (512, 8_000), (1024, 2_000)],
    2: [(2048, 1_200), (4096, 300)],
    3: [(8192, 80)],
}
CHUNK = {64: 2000, 128: 800, 256: 200, 512: 40, 1024: 10, 2048: 4, 4096: 1, 8192: 1}


def _init_worker():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def sample_chunk(args):
    N, n_samp, seed = args
    rng = np.random.default_rng(seed)
    evals_out = []
    counts = np.empty(n_samp, dtype=np.int32)
    for i in range(n_samp):
        A = rng.standard_normal((N, N))
        ev = np.linalg.eigvals(A)
        re = np.sort(ev[ev.imag == 0.0].real)
        counts[i] = re.size
        evals_out.append(re)
    return np.concatenate(evals_out), counts


def run_N(pool, N, total, base_seed):
    chunk = CHUNK[N]
    n_chunks = (total + chunk - 1) // chunk
    tasks = [(N, chunk, base_seed + 1000 * N + k) for k in range(n_chunks)]
    evs, cts = [], []
    t0 = time.time()
    done = 0
    path = os.path.join(OUTDIR, f"ginoe_N{N}.npz")
    for ev, ct in pool.imap_unordered(sample_chunk, tasks):
        evs.append(ev)
        cts.append(ct)
        done += 1
        if done % max(1, n_chunks // 20) == 0 or done == n_chunks:
            E = np.concatenate(evs)
            C = np.concatenate(cts)
            np.savez_compressed(path, evals=E, counts=C, N=N)
            print(f"N={N}: {done}/{n_chunks} chunks, {C.size} samples, "
                  f"mean #real={C.mean():.4f} (sqrt(2N/pi)={np.sqrt(2*N/np.pi):.4f}), "
                  f"{time.time()-t0:.0f}s", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260709)
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    # closed-form sanity: N=2, eigenvalues real iff tr^2 >= 4 det; E[#real] = sqrt(2)
    rng = np.random.default_rng(1)
    a, b, c, d = rng.standard_normal((4, 2_000_000))
    frac = np.mean((a + d) ** 2 >= 4 * (a * d - b * c))
    print(f"N=2 check: E[#real] = {2*frac:.5f}  (exact sqrt(2) = {np.sqrt(2):.5f})", flush=True)

    with Pool(args.workers, initializer=_init_worker) as pool:
        for N, total in WAVES[args.wave]:
            run_N(pool, N, total, args.seed + 10_000_000 * args.wave)
    print("WAVE DONE", flush=True)


if __name__ == "__main__":
    main()
