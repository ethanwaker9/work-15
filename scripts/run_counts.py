import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from girih import analysis as an
from girih.blindrot.auto import (contiguous_S, count_ks, seq_horner,
                                 seq_traversal)
from girih.blindrot.girih import girih_ks
from girih.params import GAUSS, LARGE

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def sim_mean(n, N, w, S, trials, rng, merge=False, horner=False):
    vals = []
    for _ in range(trials):
        alpha = (2 * rng.integers(0, N, n) + 1) % (2 * N)
        if horner:
            seq, e, t = seq_horner(alpha, N)
        else:
            seq, e, t = seq_traversal(alpha, N, merge_signs=merge)
        vals.append(count_ks(seq, e, t, S, w))
    return float(np.mean(vals)), float(np.std(vals))


def run(p, trials, rho_list, tag):
    n, N, w = p.n, p.N, p.window
    rng = np.random.default_rng(20260101)
    rows = []
    m, s = sim_mean(n, N, w, {(0, 1)}, trials, rng, horner=True)
    rows.append(["windowed-Horner", "2n+w+1", an.ks_horner(w, n, N), m, s])
    m, s = sim_mean(n, N, w, {(0, 1)}, trials, rng)
    rows.append(["traversal", "2n+w+1", an.ks_traversal_plain(w, n, N), m, s])
    m, s = sim_mean(n, N, w, {(0, 1)}, trials, rng, merge=True)
    rows.append(["signed-key", "4n+w+1", an.ks_signed(w, n, N), m, s])
    for K in range(0, 8):
        S = contiguous_S(K)
        m, s = sim_mean(n, N, w, S, trials, rng)
        rows.append([f"S-param K={K}", f"{2*K+3}n+2w+1",
                     an.ks_traversal_S(K, w, n, N), m, s])
    with open(os.path.join(OUT, f"counts_{tag}.csv"), "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["method", "keys", "exact", "sim_mean", "sim_std"])
        wtr.writerows(rows)
    for r in rows:
        print(f"{r[0]:18s} {r[1]:12s} exact={r[2]:9.2f} sim={r[3]:9.2f} +-{r[4]:.2f}")

    grows = []
    twoN = 2 * N
    for K in range(0, 8):
        base = an.ks_traversal_alg(K, w, n, N)
        for rho in rho_list:
            vals, used, mv = [], [], []
            for _ in range(max(8, trials // 12)):
                at = rng.uniform(0, twoN, n)
                k, u, m2, _ = girih_ks(at, N, K=K, w=w, rho=rho)
                vals.append(k)
                used.append(u / (n / 3.0))
                mv.append(m2)
            grows.append([K, 2 * K + 3, rho, base, float(np.mean(vals)),
                          float(np.std(vals)), float(np.mean(used)),
                          float(np.mean(mv))])
            print(f"girih K={K} rho={rho}: base={base:8.2f} -> {np.mean(vals):8.3f}"
                  f"  noise x{np.mean(used):.3f}  moves={np.mean(mv):.1f}")
    with open(os.path.join(OUT, f"girih_{tag}.csv"), "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["K", "key_mult", "rho", "base_ks", "girih_ks", "girih_std",
                      "noise_mult", "moves"])
        wtr.writerows(grows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    run(GAUSS, trials, [1.1, 1.25, 1.5, 2.0], "n465")
    run(LARGE, max(60, trials // 4), [1.1, 1.25, 1.5, 2.0], "n834")
