import numpy as np


def sample_extract(ct, R):
    n, q = R.n, R.q
    a, b = ct[0], ct[1]
    out = np.empty(n, dtype=np.int64)
    out[0] = a[0]
    out[1:] = -a[1:][::-1] % q
    return out % q, int(b[0]) % q


def mod_switch_lwe(a, b, q_from, q_to, rng=None):
    scale = float(q_to) / float(q_from)
    a2 = np.rint(np.asarray(a, dtype=np.float64) * scale).astype(np.int64) % q_to
    b2 = int(np.rint(float(b) * scale)) % q_to
    return a2, b2


def gen_lwe_ksk(z, s, n_out, Qks, log_base, d_ks, rng, sigma):
    base = 1 << log_base
    N = len(z)
    ksk_a = rng.integers(0, Qks, (N, d_ks, n_out)).astype(np.int64)
    e = np.rint(rng.normal(0.0, sigma, (N, d_ks))).astype(np.int64)
    inner = (ksk_a @ np.asarray(s, dtype=np.int64)) % Qks
    pw = np.array([base ** j for j in range(d_ks)], dtype=np.int64)
    msg = (np.asarray(z, dtype=np.int64)[:, None] * pw[None, :]) % Qks
    ksk_b = (inner + msg + e) % Qks
    return ksk_a, ksk_b, base


def lwe_key_switch(a, b, ksk, Qks, d_ks):
    ksk_a, ksk_b, base = ksk
    N = len(a)
    digits = np.empty((N, d_ks), dtype=np.int64)
    x = np.asarray(a, dtype=np.int64) % Qks
    for j in range(d_ks):
        digits[:, j] = x % base
        x //= base
    half = base >> 1
    carry = np.zeros(N, dtype=np.int64)
    for j in range(d_ks):
        d = digits[:, j] + carry
        carry = (d >= half).astype(np.int64)
        digits[:, j] = d - carry * base
    out_a = (-np.einsum("ij,ijk->k", digits, ksk_a)) % Qks
    out_b = (int(b) - int(np.einsum("ij,ij->", digits, ksk_b))) % Qks
    return out_a, out_b


def ksk_size_bits(N, d_ks, n_out, Qks, table_base=None):
    import math
    logq = math.ceil(math.log2(Qks))
    if table_base is None:
        return N * d_ks * (n_out + 1) * logq
    return N * d_ks * (table_base - 1) * (n_out + 1) * logq
