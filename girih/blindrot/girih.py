from ..maskfit import maskfit
from .auto import contiguous_S, count_ks, run_sequence, seq_traversal


def br_girih(inst, f, atilde, beta, K=3, w=12, rho=1.25, J=3):
    N = inst.R.n
    n = len(atilde)
    budget = rho * n / 3.0
    alpha, used, _, moves = maskfit(atilde, N, K, w, budget, J=J, g=inst.gen)
    seq, e, t = seq_traversal(alpha, N, inst.gen)
    acc = run_sequence(inst, f, beta, seq, e, t, contiguous_S(K), w)
    return acc, alpha, used, moves


def girih_ks(atilde, N, K=3, w=12, rho=1.25, J=3, g=5):
    n = len(atilde)
    budget = rho * n / 3.0
    alpha, used, _, moves = maskfit(atilde, N, K, w, budget, J=J, g=g)
    seq, e, t = seq_traversal(alpha, N, g)
    return count_ks(seq, e, t, contiguous_S(K), w), used, moves, alpha
