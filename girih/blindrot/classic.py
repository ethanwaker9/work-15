import numpy as np


def _rot(R, ct, e):
    n, q = R.n, R.q
    e = int(e) % (2 * n)
    out = np.zeros_like(ct)
    if e == 0:
        return ct.copy()
    if e < n:
        out[:, e:] = ct[:, : n - e]
        out[:, :e] = (-ct[:, n - e:]) % q
    else:
        e2 = e - n
        out[:, e2:] = (-ct[:, : n - e2]) % q
        out[:, :e2] = ct[:, n - e2:]
    return out % q


def br_ap(inst, f, alpha, beta, log_base=7):
    R = inst.R
    twoN = 2 * R.n
    base = 1 << log_base
    dr = 0
    while base ** dr < twoN:
        dr += 1
    acc = inst.trivial(R.intt(R.ntt(f) * R.ntt(R.monomial(beta)) % R.q))
    a = np.asarray(alpha, dtype=np.int64) % twoN
    for i in range(len(a)):
        x = int(a[i])
        for j in range(dr):
            v = (x // (base ** j)) % base
            if v == 0:
                continue
            acc = inst.ctx.ext_prod(acc, inst.brk_ap(i, j, v, base))
    return acc


def ap_key_count(n, twoN, log_base=7):
    base = 1 << log_base
    dr = 0
    while base ** dr < twoN:
        dr += 1
    return 2 * dr * (base - 1) * n


def ap_mult_count(n, twoN, log_base=7):
    base = 1 << log_base
    dr = 0
    while base ** dr < twoN:
        dr += 1
    return 2 * dr * (1.0 - 1.0 / base) * n


def br_ginx_binary(inst, f, alpha, beta):
    R = inst.R
    acc = inst.trivial(R.intt(R.ntt(f) * R.ntt(R.monomial(beta)) % R.q))
    a = np.asarray(alpha, dtype=np.int64) % (2 * R.n)
    for i in range(len(a)):
        t = inst.ctx.ext_prod(acc, inst.brk_sel(i, int(inst.s[i])))
        acc = (acc + _rot(R, t, int(a[i])) - t) % R.q
    return acc


def br_ginx_ternary(inst, f, alpha, beta):
    R = inst.R
    q = R.q
    acc = inst.trivial(R.intt(R.ntt(f) * R.ntt(R.monomial(beta)) % R.q))
    a = np.asarray(alpha, dtype=np.int64) % (2 * R.n)
    for i in range(len(a)):
        sp = 1 if int(inst.s[i]) == 1 else 0
        sm = 1 if int(inst.s[i]) == -1 else 0
        kp = inst.brk_sel(("p", i), sp)
        km = inst.brk_sel(("m", i), sm)
        u1 = R.ntt(R.monomial(int(a[i])) - R.monomial(0)) % q
        u2 = R.ntt(R.monomial(-int(a[i])) - R.monomial(0)) % q
        comb = (kp * u1[None, None, None, :] + km * u2[None, None, None, :]) % q
        acc = (acc + inst.ctx.ext_prod(acc, comb)) % q
    return acc


def br_ginx_gauss(inst, f, alpha, beta, nbits=4):
    R = inst.R
    acc = inst.trivial(R.intt(R.ntt(f) * R.ntt(R.monomial(beta)) % R.q))
    a = np.asarray(alpha, dtype=np.int64) % (2 * R.n)
    U = [1 << j for j in range(nbits)] + [-(1 << j) for j in range(nbits)]
    for i in range(len(a)):
        s = int(inst.s[i])
        rem = abs(s)
        sgn = 1 if s >= 0 else -1
        bits = [(rem >> j) & 1 for j in range(nbits)]
        for j in range(nbits):
            u = sgn * (1 << j)
            t = inst.ctx.ext_prod(acc, inst.brk_sel(("g", i, j), bits[j]))
            acc = (acc + _rot(R, t, int(a[i]) * u) - t) % R.q
    return acc
