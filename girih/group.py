import numpy as np

_CACHE = {}


def tables(N, g=5):
    key = (N, g)
    if key in _CACHE:
        return _CACHE[key]
    twoN = 2 * N
    M = N // 2
    dl = np.full(twoN, -1, dtype=np.int64)
    sg = np.zeros(twoN, dtype=np.int64)
    pw = np.zeros(M, dtype=np.int64)
    v = 1
    for t in range(M):
        pw[t] = v
        dl[v] = t
        sg[v] = 1
        dl[(twoN - v) % twoN] = t
        sg[(twoN - v) % twoN] = -1
        v = (v * g) % twoN
    _CACHE[key] = (dl, sg, pw)
    return _CACHE[key]


def round_to_odd(x):
    k = np.rint((np.asarray(x, dtype=np.float64) - 1.0) / 2.0)
    return (2 * k + 1).astype(np.int64)


def buckets(alpha, N, g=5):
    dl, sg, _ = tables(N, g)
    a = np.asarray(alpha, dtype=np.int64) % (2 * N)
    return dl[a], sg[a]


def transitions(alpha, N, g=5):
    dl, sg, _ = tables(N, g)
    M = N // 2
    a = np.asarray(alpha, dtype=np.int64) % (2 * N)
    t_of, s_of = dl[a], sg[a]
    occ = {}
    for i in range(len(a)):
        occ.setdefault(int(t_of[i]), {}).setdefault(int(s_of[i]), []).append(i)
    eps_old, t_old = 1, M
    seq = []
    for t in sorted(occ.keys(), reverse=True):
        signs = occ[t]
        order = [eps_old, -eps_old] if eps_old in signs else [-eps_old, eps_old]
        for e in order:
            if e not in signs:
                continue
            seq.append((t_old - t, eps_old * e, signs[e]))
            eps_old, t_old = e, t
    return seq, eps_old, t_old
