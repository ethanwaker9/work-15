import csv
import gc
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from girih import analysis as an
from girih import complexity as cx
from girih import noise as no
from girih.blindrot.auto import (br_lmkcdey, br_signed, br_sparam,
                                 br_traversal)
from girih.blindrot.classic import (br_ap, br_ginx_binary, br_ginx_gauss,
                                    br_ginx_ternary)
from girih.blindrot.girih import br_girih
from girih.keys import Instance
from girih.maskfit import maskfit
from girih.params import BINARY, GAUSS, TERNARY

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def verify(inst, acc, f, alpha, beta):
    R = inst.R
    te = (beta + int(np.dot(alpha, inst.s))) % (2 * R.n)
    ep = R.intt(R.ntt(f) * R.ntt(R.monomial(te)) % R.q)
    ph = inst.ctx.rlwe_phase(acc, inst.z_ntt)
    return int(np.max(np.abs(R.center((ph - R.center(ep)) % R.q))))


def bench(rows, p, label, make, keys_units, ext, ks, extfac, se2=None,
          trials=4, seed=11):
    rng = np.random.default_rng(seed)
    times, ntts, exts, kss, errs = [], [], [], [], []
    for _ in range(trials):
        inst = Instance(p, seed=seed)
        R = inst.R
        twoN = 2 * p.N
        atilde = rng.uniform(0, twoN, p.n)
        alpha = ((2 * np.rint((atilde - 1) / 2) + 1).astype(np.int64)) % twoN
        beta = int(rng.integers(0, twoN))
        f = rng.integers(0, R.q, p.N).astype(np.int64)
        acc, used_alpha = make(inst, f, alpha, atilde, beta)
        errs.append(verify(inst, acc, f, used_alpha, beta))
        inst.ctx.reset_stats()
        gc.collect()
        t0 = time.perf_counter()
        make(inst, f, alpha, atilde, beta)
        times.append(time.perf_counter() - t0)
        ntts.append(R.ntt_count)
        exts.append(inst.ctx.stats["ext"])
        kss.append(inst.ctx.stats["ks"])
        del inst
        gc.collect()
    fail, _, _ = no.method_failure(p, ext, ks, extfac, se2)
    row = [label, p.name, p.n, p.N, keys_units, cx.to_mib(keys_units, p),
           ext, ks, cx.ntt_count(p, ext, ks), float(np.mean(exts)),
           float(np.mean(kss)), float(np.mean(ntts)),
           float(np.median(times)) * 1000.0, int(max(errs)), fail]
    rows.append(row)
    print(f"{label:22s} keys={keys_units:8.0f} ({cx.to_mib(keys_units,p):8.2f} MiB) "
          f"ext={np.mean(exts):6.1f} ks={np.mean(kss):7.2f} ntt={np.mean(ntts):7.1f} "
          f"t={row[12]:8.1f} ms  err=2^{np.log2(max(1,max(errs))):.1f} fail=2^{fail:.1f}")
    return row


def main(trials=4):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    p, w = GAUSS, GAUSS.window
    for lb in (3, 5, 7):
        kk, ee, _ = cx.ap_counts(p, lb)
        bench(rows, p, f"AP (Br=2^{lb})",
              lambda i, f, a, at, b, lb=lb: (br_ap(i, f, a, b, lb), a),
              kk, ee, 0.0, 2.0, trials=max(2, trials // 2))
    bench(rows, BINARY, "GINX binary",
          lambda i, f, a, at, b: (br_ginx_binary(i, f, a, b), a),
          2 * BINARY.n, BINARY.n, 0.0, 4.0, trials=trials)
    bench(rows, TERNARY, "GINX* ternary",
          lambda i, f, a, at, b: (br_ginx_ternary(i, f, a, b), a),
          4 * TERNARY.n, TERNARY.n, 0.0, 8.0, trials=trials)
    bench(rows, p, "GINX gaussian",
          lambda i, f, a, at, b: (br_ginx_gauss(i, f, a, b, 4), a),
          8 * p.n, 4 * p.n, 0.0, 4.0, trials=max(2, trials // 2))
    bench(rows, p, "LMKCDEY",
          lambda i, f, a, at, b: (br_lmkcdey(i, f, a, b, w), a),
          2 * p.n + w + 1, p.n, an.ks_horner(w, p.n, p.N), 2.0, trials=trials)
    bench(rows, p, "Traversal",
          lambda i, f, a, at, b: (br_traversal(i, f, a, b, w), a),
          2 * p.n + w + 1, p.n, an.ks_traversal_plain(w, p.n, p.N), 2.0,
          trials=trials)
    bench(rows, p, "Signed keys",
          lambda i, f, a, at, b: (br_signed(i, f, a, b, w), a),
          4 * p.n + w + 1, p.n, an.ks_signed(w, p.n, p.N), 2.0, trials=trials)
    for K in (0, 1, 2, 3, 4, 5, 6, 7):
        bench(rows, p, f"S-param K={K}",
              lambda i, f, a, at, b, K=K: (br_sparam(i, f, a, b, K, w), a),
              p.n * (2 * K + 3) + 2 * w + 1, p.n,
              an.ks_traversal_alg(K, w, p.n, p.N), 2.0, trials=trials)
    rng2 = np.random.default_rng(777)
    for K in (0, 1, 2, 3, 4, 5):
        est = [maskfit(rng2.uniform(0, 2 * p.N, p.n), p.N, K, w,
                       1.25 * p.n / 3.0)[1:3] for _ in range(30)]
        se2 = float(np.mean([e[0] for e in est]))
        ksv = float(np.mean([e[1] for e in est]))

        def mk(i, f, a, at, b, K=K):
            acc, al, _, _ = br_girih(i, f, at, b, K=K, w=w, rho=1.25)
            return acc, al
        bench(rows, p, f"Girih K={K}", mk, p.n * (2 * K + 3) + 2 * w + 1,
              p.n, ksv, 2.0, se2, trials=trials)

    with open(os.path.join(OUT, "benchmark.csv"), "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["method", "params", "n", "N", "key_units", "key_MiB",
                      "ext_model", "ks_model", "ntt_model", "ext_meas",
                      "ks_meas", "ntt_meas", "time_ms", "max_abs_err",
                      "log2_fail"])
        wtr.writerows(rows)
    with open(os.path.join(OUT, "platform.txt"), "w") as fh:
        fh.write(platform.platform() + "\n" + str(platform.processor()) + "\n"
                 + sys.version.replace("\n", " ") + "\nnumpy " + np.__version__
                 + "\n")
    print("\nwrote", os.path.join(OUT, "benchmark.csv"))


if __name__ == "__main__":
    main(trials=int(sys.argv[1]) if len(sys.argv) > 1 else 4)
