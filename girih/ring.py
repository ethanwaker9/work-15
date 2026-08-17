import numpy as np

_TABLE_CACHE = {}


def _is_prime(x):
    if x < 2:
        return False
    small = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
    for p in small:
        if x % p == 0:
            return x == p
    d, r = x - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in small:
        y = pow(a, d, x)
        if y in (1, x - 1):
            continue
        ok = False
        for _ in range(r - 1):
            y = y * y % x
            if y == x - 1:
                ok = True
                break
        if not ok:
            return False
    return True


def _primitive_root(q):
    fac, m, d = set(), q - 1, 2
    while d * d <= m:
        while m % d == 0:
            fac.add(d)
            m //= d
        d += 1
    if m > 1:
        fac.add(m)
    for g in range(2, 5000):
        if all(pow(g, (q - 1) // f, q) != 1 for f in fac):
            return g
    raise RuntimeError("no primitive root found")


def find_ntt_prime(n, upper_bits):
    m = 2 * n
    k = (1 << upper_bits) // m
    while k > 0:
        q = k * m + 1
        if q <= (1 << upper_bits) and _is_prime(q):
            return q
        k -= 1
    raise RuntimeError("no ntt prime found")


def _brv(i, bits):
    r = 0
    for b in range(bits):
        r |= ((i >> b) & 1) << (bits - 1 - b)
    return r


def _tables(n, q):
    key = (n, q)
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    g = _primitive_root(q)
    psi = pow(g, (q - 1) // (2 * n), q)
    assert pow(psi, n, q) == q - 1
    ipsi = pow(psi, q - 2, q)
    bits = int(np.log2(n))
    zetas = np.ones(n, dtype=np.int64)
    izetas = np.ones(n, dtype=np.int64)
    for i in range(n):
        zetas[i] = pow(psi, _brv(i, bits), q)
        izetas[i] = pow(ipsi, _brv(i, bits), q)
    ninv = pow(n, q - 2, q)
    _TABLE_CACHE[key] = (zetas, izetas, ninv)
    return _TABLE_CACHE[key]


class Ring:
    def __init__(self, n, q):
        assert n & (n - 1) == 0 and n >= 2
        assert (q - 1) % (2 * n) == 0
        self.n = n
        self.q = q
        self.zetas, self.izetas, self.ninv = _tables(n, q)
        self.logn = int(np.log2(n))
        self.ntt_count = 0

    def reset_counter(self):
        self.ntt_count = 0

    def ntt(self, a):
        q, n = self.q, self.n
        x = np.ascontiguousarray(a, dtype=np.int64) % q
        single = x.ndim == 1
        if single:
            x = x[None, :]
        self.ntt_count += x.shape[0]
        m, t = 1, n
        while m < n:
            t >>= 1
            y = x.reshape(x.shape[0], m, 2 * t)
            u = y[:, :, :t]
            v = y[:, :, t:] * self.zetas[m:2 * m][None, :, None] % q
            x = np.concatenate(((u + v) % q, (u - v) % q), axis=2).reshape(x.shape[0], n)
            m <<= 1
        return x[0] if single else x

    def intt(self, a):
        q, n = self.q, self.n
        x = np.ascontiguousarray(a, dtype=np.int64) % q
        single = x.ndim == 1
        if single:
            x = x[None, :]
        self.ntt_count += x.shape[0]
        t, h = 1, n >> 1
        while h >= 1:
            y = x.reshape(x.shape[0], h, 2 * t)
            u = y[:, :, :t]
            v = y[:, :, t:]
            lo = (u + v) % q
            hi = (u - v) * self.izetas[h:2 * h][None, :, None] % q
            x = np.concatenate((lo, hi), axis=2).reshape(x.shape[0], n)
            t <<= 1
            h >>= 1
        x = x * self.ninv % q
        return x[0] if single else x

    def mul(self, a, b):
        return self.intt(self.ntt(a) * self.ntt(b) % self.q)

    def zeros(self, *shape):
        return np.zeros(shape + (self.n,) if shape else (self.n,), dtype=np.int64)

    def center(self, a):
        q = self.q
        r = np.asarray(a) % q
        return np.where(r > q // 2, r - q, r)

    def automorphism(self, a, t):
        n, q = self.n, self.q
        a = np.asarray(a)
        idx = (np.arange(n) * (t % (2 * n))) % (2 * n)
        sign = np.where(idx < n, 1, -1)
        pos = idx % n
        out = np.zeros(a.shape, dtype=np.int64)
        out[..., pos] = a * sign
        return out % q

    def monomial(self, e, c=1):
        n, q = self.n, self.q
        e = int(e) % (2 * n)
        out = np.zeros(n, dtype=np.int64)
        if e < n:
            out[e] = c % q
        else:
            out[e - n] = (-c) % q
        return out
