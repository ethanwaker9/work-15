import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from girih import complexity as cx
from girih.blindrot.auto import br_lmkcdey, br_sparam
from girih.blindrot.girih import br_girih
from girih.fhew import (gen_lwe_ksk, ksk_size_bits, lwe_key_switch,
                        mod_switch_lwe, sample_extract)
from girih.keys import Instance
from girih.params import GAUSS

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def main(trials=5):
    os.makedirs(OUT, exist_ok=True)
    p = GAUSS
    inst = Instance(p, seed=5)
    R = inst.R
    rng = np.random.default_rng(6)
    Qks = 1 << p.log_Qks
    ksk = gen_lwe_ksk(inst.z, inst.s, p.n, Qks, 5, p.dks, rng,
                      np.sqrt(p.err_var))
    twoN = 2 * p.N
    f = rng.integers(0, R.q, p.N).astype(np.int64)
    atilde = rng.uniform(0, twoN, p.n)
    alpha = ((2 * np.rint((atilde - 1) / 2) + 1).astype(np.int64)) % twoN
    beta = int(rng.integers(0, twoN))

    def tail(acc):
        a, b = sample_extract(acc, R)
        a, b = mod_switch_lwe(a, b, R.q, Qks)
        a, b = lwe_key_switch(a, b, ksk, Qks, p.dks)
        return mod_switch_lwe(a, b, Qks, twoN)

    acc = br_lmkcdey(inst, f, alpha, beta, p.window)
    tail(acc)
    ts = []
    for _ in range(trials):
        t0 = time.perf_counter()
        tail(acc)
        ts.append(time.perf_counter() - t0)
    t_tail = float(np.median(ts)) * 1000.0
    rows = []
    for label, fn in (("LMKCDEY", lambda: br_lmkcdey(inst, f, alpha, beta, p.window)),
                      ("S-param K=7", lambda: br_sparam(inst, f, alpha, beta, 7, p.window)),
                      ("Girih K=4", lambda: br_girih(inst, f, atilde, beta, K=4,
                                                     w=p.window, rho=1.25)[0])):
        fn()
        ts = []
        for _ in range(trials):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        t_br = float(np.median(ts)) * 1000.0
        rows.append([label, t_br, t_tail, t_br + t_tail,
                     100.0 * t_br / (t_br + t_tail)])
        print(f"{label:14s} blind rot {t_br:8.1f} ms  tail {t_tail:6.1f} ms  "
              f"gate {t_br + t_tail:8.1f} ms  ({100*t_br/(t_br+t_tail):.1f}% in BR)")
    print("ksk scalar form: %.1f MiB" %
          (ksk_size_bits(p.N, p.dks, p.n, Qks) / 8 / 1024 ** 2))
    print("ksk table form (B=2^5): %.1f MiB" %
          (ksk_size_bits(p.N, p.dks, p.n, Qks, 32) / 8 / 1024 ** 2))
    with open(os.path.join(OUT, "gate.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "blindrot_ms", "tail_ms", "gate_ms", "pct_br"])
        w.writerows(rows)


if __name__ == "__main__":
    main(trials=int(sys.argv[1]) if len(sys.argv) > 1 else 5)
