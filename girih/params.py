from dataclasses import dataclass, field

from .ring import find_ntt_prime


@dataclass
class Params:
    name: str
    n: int
    N: int
    log_Q: int
    log_Bg: int
    dg: int
    log_Qks: int
    dks: int
    key_dist: str
    key_var: float
    err_var: float
    window: int = 12
    Q: int = field(init=False)

    def __post_init__(self):
        self.Q = find_ntt_prime(self.N, self.log_Q)

    @property
    def q(self):
        return 2 * self.N

    @property
    def M(self):
        return self.N // 2

    def key_norm_sq(self):
        if self.key_dist == "binary":
            return self.n / 2.0
        if self.key_dist == "ternary":
            return 2.0 * self.n / 3.0
        return self.n * self.key_var

    def rlwe_key_norm_sq(self):
        return self.N * self.key_var


GAUSS = Params(
    name="GIRIH-128",
    n=465,
    N=1024,
    log_Q=28,
    log_Bg=9,
    dg=3,
    log_Qks=14,
    dks=2,
    key_dist="gaussian",
    key_var=3.2,
    err_var=3.2,
    window=12,
)

TERNARY = Params(
    name="tGINX-128",
    n=531,
    N=1024,
    log_Q=26,
    log_Bg=7,
    dg=4,
    log_Qks=14,
    dks=2,
    key_dist="ternary",
    key_var=2.0 / 3.0,
    err_var=3.2,
    window=12,
)

BINARY = Params(
    name="bGINX-128",
    n=571,
    N=1024,
    log_Q=25,
    log_Bg=7,
    dg=4,
    log_Qks=14,
    dks=2,
    key_dist="binary",
    key_var=0.25,
    err_var=3.2,
    window=12,
)

LARGE = Params(
    name="GIRIH-2048",
    n=834,
    N=2048,
    log_Q=28,
    log_Bg=9,
    dg=3,
    log_Qks=14,
    dks=2,
    key_dist="gaussian",
    key_var=3.2,
    err_var=3.2,
    window=14,
)

ALL_PARAMS = {p.name: p for p in (GAUSS, TERNARY, BINARY, LARGE)}
