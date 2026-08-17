import numpy as np

from .gadget import Gadget
from .ops import Context
from .ring import Ring


def sample_lwe_key(params, rng):
    n = params.n
    if params.key_dist == "binary":
        return rng.integers(0, 2, n).astype(np.int64)
    if params.key_dist == "ternary":
        return rng.integers(-1, 2, n).astype(np.int64)
    return np.rint(rng.normal(0.0, np.sqrt(params.key_var), n)).astype(np.int64)


def sample_rlwe_key(params, rng):
    return np.rint(rng.normal(0.0, np.sqrt(params.key_var), params.N)).astype(np.int64)


class Instance:
    def __init__(self, params, seed=0):
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.R = Ring(params.N, params.Q)
        self.G = Gadget(self.R, params.log_Bg, params.dg)
        self.ctx = Context(self.R, self.G, np.sqrt(params.err_var), self.rng)
        self.s = sample_lwe_key(params, self.rng)
        self.z = sample_rlwe_key(params, self.rng)
        self.z_ntt = self.R.ntt(self.z % self.R.q)
        self.gen = 5
        self._brk_cache = {}
        self._ak_cache = {}
        self._psi_cache = {}

    def rgsw(self, m_poly):
        ctx, R = self.ctx, self.R
        mz = R.intt(R.ntt(m_poly) * self.z_ntt % R.q)
        k0 = ctx.rlwep_enc(self.z_ntt, (-mz) % R.q)
        k1 = ctx.rlwep_enc(self.z_ntt, m_poly % R.q)
        return np.stack([ctx.to_ntt(k0), ctx.to_ntt(k1)])

    def rgsw_psi(self, m_poly, t):
        ctx, R = self.ctx, self.R
        zt = R.automorphism(self.z % R.q, t)
        mzt = R.intt(R.ntt(m_poly) * R.ntt(zt) % R.q)
        k0 = ctx.rlwep_enc(self.z_ntt, (-mzt) % R.q)
        k1 = ctx.rlwep_enc(self.z_ntt, m_poly % R.q)
        return np.stack([ctx.to_ntt(k0), ctx.to_ntt(k1)])

    def brk(self, i, c=1):
        key = (i, c)
        if key not in self._brk_cache:
            e = (c * int(self.s[i])) % (2 * self.R.n)
            self._brk_cache[key] = self.rgsw(self.R.monomial(e))
        return self._brk_cache[key]

    def brk_psi(self, i, t, c=1):
        key = (i, t, c)
        if key not in self._psi_cache:
            e = (c * int(self.s[i])) % (2 * self.R.n)
            self._psi_cache[key] = self.rgsw_psi(self.R.monomial(e), t)
        return self._psi_cache[key]

    def brk_bit(self, i, j, u):
        key = ("bit", i, j, u)
        if key not in self._brk_cache:
            bit = (int(self.s[i]) >> j) & 1 if u == 1 else 0
            self._brk_cache[key] = self.rgsw(self.R.monomial(0, bit))
        return self._brk_cache[key]

    def brk_sel(self, i, val):
        key = ("sel", i, val)
        if key not in self._brk_cache:
            self._brk_cache[key] = self.rgsw(self.R.monomial(0, val))
        return self._brk_cache[key]

    def brk_ap(self, i, j, v, base):
        key = ("ap", i, j, v)
        if key not in self._brk_cache:
            e = (v * (base ** j) * int(self.s[i])) % (2 * self.R.n)
            self._brk_cache[key] = self.rgsw(self.R.monomial(e))
        return self._brk_cache[key]

    def ak(self, t):
        if t not in self._ak_cache:
            R, ctx = self.R, self.ctx
            zt = R.automorphism(self.z % R.q, t)
            self._ak_cache[t] = ctx.to_ntt(ctx.rlwep_enc(self.z_ntt, (-zt) % R.q))
        return self._ak_cache[t]

    def trivial(self, poly):
        return np.stack([self.R.zeros(), poly % self.R.q])

    def phase(self, ct):
        return self.ctx.rlwe_phase(ct, self.z_ntt)
