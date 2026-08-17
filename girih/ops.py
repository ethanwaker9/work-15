import numpy as np


class Context:
    def __init__(self, ring, gadget, sigma, rng):
        self.R = ring
        self.G = gadget
        self.sigma = sigma
        self.rng = rng
        self.stats = {"ext": 0, "ks": 0, "odot": 0}

    def reset_stats(self):
        self.stats = {"ext": 0, "ks": 0, "odot": 0}
        self.R.reset_counter()

    def noise(self, shape):
        return np.rint(self.rng.normal(0.0, self.sigma, shape)).astype(np.int64)

    def rlwe_enc(self, z_ntt, m):
        R = self.R
        a = self.rng.integers(0, R.q, R.n).astype(np.int64)
        e = self.noise(R.n)
        b = (R.intt(R.ntt(a) * z_ntt % R.q) + m + e) % R.q
        return np.stack([a, b])

    def rlwep_enc(self, z_ntt, m):
        R, G = self.R, self.G
        out = np.zeros((G.levels, 2, R.n), dtype=np.int64)
        for j in range(G.levels):
            out[j] = self.rlwe_enc(z_ntt, (m * int(G.vec[j])) % R.q)
        return out

    def to_ntt(self, key):
        R = self.R
        sh = key.shape
        flat = key.reshape(-1, R.n)
        saved = R.ntt_count
        out = R.ntt(flat).reshape(sh)
        R.ntt_count = saved
        return out

    def odot(self, t, keyn):
        R, G = self.R, self.G
        self.stats["odot"] += 1
        d = G.decompose(t)
        D = R.ntt(d % R.q)
        acc = (D[:, None, :] * keyn).sum(axis=0) % R.q
        return R.intt(acc)

    def ext_prod(self, ct, rgsw_ntt):
        R = self.R
        self.stats["ext"] += 1
        d0 = self.G.decompose(ct[0])
        d1 = self.G.decompose(ct[1])
        D = R.ntt(np.concatenate([d0, d1]) % R.q)
        L = self.G.levels
        acc = (D[:L, None, :] * rgsw_ntt[0]).sum(axis=0)
        acc += (D[L:, None, :] * rgsw_ntt[1]).sum(axis=0)
        return R.intt(acc % R.q)

    def ext_prod_auto(self, ct, t, rgsw_psi_ntt):
        R = self.R
        return self.ext_prod(R.automorphism(ct, t), rgsw_psi_ntt)

    def key_switch_auto(self, ct, t, ak_ntt):
        R = self.R
        self.stats["ks"] += 1
        c = R.automorphism(ct, t)
        d = self.G.decompose(c[0])
        D = R.ntt(d % R.q)
        acc = (D[:, None, :] * ak_ntt).sum(axis=0) % R.q
        out = R.intt(acc)
        out[1] = (out[1] + c[1]) % R.q
        return out

    def rlwe_phase(self, ct, z_ntt):
        R = self.R
        return R.center((ct[1] - R.intt(R.ntt(ct[0]) * z_ntt % R.q)) % R.q)
