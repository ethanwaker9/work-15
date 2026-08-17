import numpy as np


def B(c, n, N):
    if c <= 0:
        return 1.0
    if c >= N:
        return 0.0
    return (1.0 - c / float(N)) ** n


def A(c, n, N):
    return B(2 * c, n, N)


def occupied_positions(n, N):
    return (N / 2.0) * (1.0 - A(1, n, N))


def double_sign_positions(n, N):
    return (N / 2.0) * (1.0 - 2.0 * B(1, n, N) + B(2, n, N))


def trans_prob(d, s, n, N):
    M = N / 2.0
    if d == 0:
        return M * (1.0 - 2.0 * B(1, n, N) + B(2, n, N)) if s == -1 else 0.0
    if s == 1:
        return M * ((B(2 * d - 2, n, N) - B(2 * d - 1, n, N))
                    - (B(2 * d, n, N) - B(2 * d + 1, n, N)))
    return M * ((B(2 * d - 1, n, N) - B(2 * d, n, N))
                - (B(2 * d + 1, n, N) - B(2 * d + 2, n, N)))


def total_transitions(n, N):
    return double_sign_positions(n, N) + occupied_positions(n, N) + 1.0


def ks_traversal_S(K, w, n, N, jmax=200):
    M = N // 2
    tot = 0.0
    for j in range(jmax):
        c = K + j * w
        if c >= M:
            break
        tot += (M - c) * (A(c, n, N) - A(c + 1, n, N))
    return tot


def final_term(w, n, N, jmax=200):
    s = 0.5 * (1.0 - A(1, n, N))
    for j in range(jmax):
        c = j * w + 1
        if 2 * c >= N:
            break
        s += A(c, n, N)
    return s


def ks_traversal_alg(K, w, n, N):
    return ks_traversal_S(K, w, n, N) + final_term(w, n, N)


def ks_traversal_plain(w, n, N):
    return (double_sign_positions(n, N) + ks_traversal_S(0, w, n, N)
            + final_term(w, n, N))


def ks_signed(w, n, N):
    return ks_traversal_S(0, w, n, N) + final_term(w, n, N)


def ks_horner(w, n, N, jmax=400):
    M = N // 2
    tot = 0.0
    tail = 0.0
    for j in range(jmax):
        c = j * w
        if c >= M:
            break
        tot += (M - c) * (B(c, n, N) - B(c + 1, n, N))
        tail += B(c + 1, n, N)
    return 2.0 * tot + 2.0 * tail


def ks_optimal_S(size, w, n, N, dmax=40):
    cands = []
    for d in range(0, dmax):
        for s in (1, -1):
            if d == 0 and s == 1:
                continue
            cands.append(((d, s), trans_prob(d, s, n, N)))
    cands.sort(key=lambda x: -x[1])
    chosen = [(0, 1)] + [c[0] for c in cands[: size - 1]]
    free = sum(trans_prob(d, s, n, N) for (d, s) in chosen if (d, s) != (0, 1))
    return total_transitions(n, N) - free, set(chosen)


def optimal_window(K, n, N, cost_ks, cost_key, wmax=64):
    best = None
    for w in range(1, wmax + 1):
        val = cost_ks * ks_traversal_S(K, w, n, N) + cost_key * (2 * w + 1)
        if best is None or val < best[0]:
            best = (val, w)
    return best[1]


def cyclic_ks(K, w, n, Nphi, jmax=400):
    tot = 0.0
    for j in range(jmax):
        c = K + j * w
        if c >= Nphi:
            break
        tot += Nphi * (B(c, n, Nphi) - B(c + 1, n, Nphi))
    return tot


def sheet_ks(K, w, n, Nphi, sheets, jmax=400):
    M = Nphi / float(sheets)
    tot = 0.0
    for j in range(jmax):
        c = K + j * w
        if sheets * c >= Nphi:
            break
        tot += M * (B(sheets * c, n, Nphi) - B(sheets * (c + 1), n, Nphi))
    return tot


def sheet_cost_at_budget(budget, w, n, Nphi, sheets):
    K = max(0, budget // sheets - 1)
    return sheet_ks(K, w, n, Nphi, sheets)
