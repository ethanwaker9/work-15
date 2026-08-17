import math


def rlwep_bits(p):
    return p.dg * 2 * p.N * math.ceil(math.log2(p.Q))


def to_mib(units, p):
    return units * rlwep_bits(p) / 8.0 / (1024.0 ** 2)


def ap_counts(p, log_base):
    base = 1 << log_base
    dr = math.ceil(math.log(2.0 * p.N) / math.log(base))
    keys = 2 * dr * (base - 1) * p.n
    ext = dr * (1.0 - 1.0 / base) * p.n
    return keys, ext, 0.0


def ginx_counts(p, u_size):
    return 2 * u_size * p.n, u_size * p.n, 0.0


def ginx_star_counts(p):
    return 4 * p.n, 1.0 * p.n, 0.0


def lmkcdey_counts(p, w, ks):
    return 2 * p.n + w + 1, 1.0 * p.n, ks


def signed_counts(p, w, ks):
    return 4 * p.n + w + 1, 1.0 * p.n, ks


def sparam_counts(p, s_size, w, ks):
    return p.n * (s_size + 1) + 2 * w + 1, 1.0 * p.n, ks


def ntt_count(p, ext, ks):
    return ext * (2 * p.dg + 2) + ks * (p.dg + 2)


def odot_count(p, ext, ks):
    return 2 * ext + ks
