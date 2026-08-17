import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from girih.blindrot.auto import (br_lmkcdey, br_signed, br_sparam,
                                 br_traversal)
from girih.blindrot.classic import (br_ap, br_ginx_binary, br_ginx_gauss,
                                    br_ginx_ternary)
from girih.blindrot.girih import br_girih
from girih.keys import Instance
from girih.params import BINARY, GAUSS, TERNARY


def check(p, label, run, seed=3, trials=2):
    worst = 0
    for k in range(trials):
        inst = Instance(p, seed=seed + k)
        R = inst.R
        rng = np.random.default_rng(100 + k)
        twoN = 2 * p.N
        atilde = rng.uniform(0, twoN, p.n)
        alpha = ((2 * np.rint((atilde - 1) / 2) + 1).astype(np.int64)) % twoN
        beta = int(rng.integers(0, twoN))
        f = rng.integers(0, R.q, p.N).astype(np.int64)
        acc, used = run(inst, f, alpha, atilde, beta)
        te = (beta + int(np.dot(used, inst.s))) % twoN
        ep = R.intt(R.ntt(f) * R.ntt(R.monomial(te)) % R.q)
        ph = inst.ctx.rlwe_phase(acc, inst.z_ntt)
        err = int(np.max(np.abs(R.center((ph - R.center(ep)) % R.q))))
        worst = max(worst, err)
    ok = worst < p.Q // 8
    print(f"{label:24s} max |error| = 2^{np.log2(max(1,worst)):5.2f}   "
          f"radius = 2^{np.log2(p.Q//8):5.2f}   {'OK' if ok else 'FAIL'}")
    return ok


def main():
    p, w = GAUSS, GAUSS.window
    good = True
    good &= check(p, "AP (Br=2^7)",
                  lambda i, f, a, at, b: (br_ap(i, f, a, b, 7), a))
    good &= check(BINARY, "GINX binary",
                  lambda i, f, a, at, b: (br_ginx_binary(i, f, a, b), a))
    good &= check(TERNARY, "GINX* ternary",
                  lambda i, f, a, at, b: (br_ginx_ternary(i, f, a, b), a))
    good &= check(p, "GINX gaussian",
                  lambda i, f, a, at, b: (br_ginx_gauss(i, f, a, b, 4), a))
    good &= check(p, "LMKCDEY",
                  lambda i, f, a, at, b: (br_lmkcdey(i, f, a, b, w), a))
    good &= check(p, "traversal",
                  lambda i, f, a, at, b: (br_traversal(i, f, a, b, w), a))
    good &= check(p, "signed keys",
                  lambda i, f, a, at, b: (br_signed(i, f, a, b, w), a))
    for K in (1, 3, 5):
        good &= check(p, f"shortcut S_{K}",
                      lambda i, f, a, at, b, K=K: (br_sparam(i, f, a, b, K, w), a))
    for K in (1, 3, 5):
        def mk(i, f, a, at, b, K=K):
            acc, al, _, _ = br_girih(i, f, at, b, K=K, w=w, rho=1.25)
            return acc, al
        good &= check(p, f"Girih K={K}", mk)
    print("\nall implementations correct" if good else "\nFAILURE")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
