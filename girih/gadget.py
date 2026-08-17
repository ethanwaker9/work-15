import numpy as np


class Gadget:
    def __init__(self, ring, log_base, levels):
        self.ring = ring
        self.log_base = log_base
        self.levels = levels
        self.base = 1 << log_base
        q = ring.q
        total = 1
        while (1 << (total * log_base)) < q:
            total += 1
        self.total = total
        self.shift = (total - levels) * log_base
        self.vec = np.array(
            [(1 << (self.shift + j * log_base)) % q for j in range(levels)],
            dtype=np.int64,
        )

    def decompose(self, a):
        q = self.ring.q
        b = self.base
        half = b >> 1
        x = self.ring.center(a)
        r = (x + (1 << (self.shift - 1))) >> self.shift if self.shift > 0 else x.copy()
        out = np.zeros((self.levels,) + np.shape(a), dtype=np.int64)
        carry = np.zeros(np.shape(a), dtype=np.int64)
        for j in range(self.levels):
            d = (r >> (j * self.log_base)) & (b - 1)
            d = d + carry
            carry = (d >= half).astype(np.int64)
            d = d - carry * b
            out[j] = d
        return out

    def var_decomp(self):
        return (self.base ** 2) / 12.0

    def var_round(self):
        return (float(1 << self.shift) ** 2) / 12.0 if self.shift > 0 else 0.0
