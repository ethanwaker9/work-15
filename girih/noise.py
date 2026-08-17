import math


def erfc_log2(x):
    if x <= 0:
        return 0.0
    return math.log2(math.erfc(x / math.sqrt(2.0)) + 1e-300)


def var_odot(p):
    Bg = float(1 << p.log_Bg)
    return p.dg * p.N * (Bg * Bg / 12.0) * p.err_var


def acc_variance(p, n_ext, n_ks, ext_factor=2.0):
    v = var_odot(p)
    return ext_factor * n_ext * v + n_ks * v


def gate_variance(p, sigma_acc_sq, sum_e2=None):
    if sum_e2 is None:
        sum_e2 = p.n / 3.0
    q = float(p.q)
    Q = float(p.Q)
    Qks = float(1 << p.log_Qks)
    v_ks = p.err_var * p.N * p.dks
    v_ms1 = (p.rlwe_key_norm_sq() + 1.0) / 12.0
    v_ms2 = p.key_var * sum_e2 + 1.0 / 3.0
    return ((q / Q) ** 2) * 2.0 * sigma_acc_sq + ((q / Qks) ** 2) * (v_ks + v_ms1) + v_ms2


def failure_log2(p, var_total):
    thr = p.q / 8.0
    return erfc_log2(thr / math.sqrt(var_total))


def method_failure(p, n_ext, n_ks, ext_factor=2.0, sum_e2=None):
    sa = acc_variance(p, n_ext, n_ks, ext_factor)
    vt = gate_variance(p, sa, sum_e2)
    return failure_log2(p, vt), vt, sa


def max_sum_e2(p, n_ext, n_ks, ext_factor=2.0, target_log2=-32.0):
    lo, hi = p.n / 3.0, 200.0 * p.n
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f, _, _ = method_failure(p, n_ext, n_ks, ext_factor, mid)
        if f <= target_log2:
            lo = mid
        else:
            hi = mid
    return lo
