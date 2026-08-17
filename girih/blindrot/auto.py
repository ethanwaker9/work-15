import numpy as np

from ..group import tables


def build_groups(alpha, N, g=5):
    dl, sg, _ = tables(N, g)
    a = np.asarray(alpha, dtype=np.int64) % (2 * N)
    pos, sign = dl[a], sg[a]
    occ = {}
    for i in range(len(a)):
        occ.setdefault(int(pos[i]), {}).setdefault(int(sign[i]), []).append(i)
    return occ


def seq_traversal(alpha, N, g=5, merge_signs=False):
    M = N // 2
    occ = build_groups(alpha, N, g)
    eps, t_old = 1, M
    seq = []
    for t in sorted(occ.keys(), reverse=True):
        signs = occ[t]
        if merge_signs:
            e = eps if eps in signs else next(iter(signs))
            items = []
            for sv in signs:
                for i in signs[sv]:
                    items.append((i, 1 if int(sv) == e else -1))
            seq.append((t_old - t, eps * e, items))
            eps, t_old = e, t
        else:
            order = [eps, -eps] if eps in signs else [-eps, eps]
            for e in order:
                if e not in signs:
                    continue
                seq.append((t_old - t, eps * e, [(i, 1) for i in signs[e]]))
                eps, t_old = e, t
    return seq, eps, t_old


def seq_horner(alpha, N, g=5):
    M = N // 2
    occ = build_groups(alpha, N, g)
    eps, t_old = 1, M
    seq = []
    for target in (-1, 1):
        for t in sorted(occ.keys(), reverse=True):
            if target not in occ[t]:
                continue
            seq.append((t_old - t, eps * target, [(i, 1) for i in occ[t][target]]))
            eps, t_old = target, t
        if target == -1:
            if t_old != 0:
                seq.append((t_old, 1, []))
                t_old = 0
            t_old = M
    return seq, eps, t_old


def _window(inst, acc, delta, sigma, w):
    R = inst.R
    twoN = 2 * R.n
    g = inst.gen
    if delta == 0:
        if sigma == 1:
            return acc
        u = twoN - 1
        return inst.ctx.key_switch_auto(acc, u, inst.ak(u))
    qq, r = divmod(delta - 1, w)
    r += 1
    gw = pow(g, w, twoN)
    for _ in range(qq):
        acc = inst.ctx.key_switch_auto(acc, gw, inst.ak(gw))
    u = (sigma * pow(g, r, twoN)) % twoN
    return inst.ctx.key_switch_auto(acc, u, inst.ak(u))


def _pick(S, delta, sigma, Kmax):
    for dd in range(min(delta, Kmax), -1, -1):
        if (dd, sigma) in S:
            return dd, sigma
        if (dd, -sigma) in S:
            return dd, -sigma
    return 0, 1


def run_sequence(inst, f, beta, seq, eps_end, t_end, S, w):
    R = inst.R
    twoN = 2 * R.n
    g = inst.gen
    Kmax = max(d for (d, _) in S)
    acc = inst.trivial(R.intt(R.ntt(f) * R.ntt(R.monomial(beta)) % R.q))
    for (delta, sigma, items) in seq:
        if not items:
            acc = _window(inst, acc, delta, sigma, w)
            continue
        d, s = _pick(S, delta, sigma, Kmax)
        acc = _window(inst, acc, delta - d, sigma * s, w)
        first = True
        for (i, c) in items:
            if first and (d, s) != (0, 1):
                t = (s * pow(g, d, twoN)) % twoN
                acc = inst.ctx.ext_prod_auto(acc, t, inst.brk_psi(i, t, c))
            else:
                acc = inst.ctx.ext_prod(acc, inst.brk(i, c))
            first = False
    return _window(inst, acc, t_end, eps_end, w)


def contiguous_S(K, signed=True):
    if K < 0:
        return {(0, 1)}
    if not signed:
        return {(d, 1) for d in range(K + 1)}
    return {(d, s) for d in range(K + 1) for s in (1, -1)}


def count_ks(seq, eps_end, t_end, S, w):
    Kmax = max(d for (d, _) in S)
    tot = 0

    def wc(delta, sigma):
        if delta == 0:
            return 0 if sigma == 1 else 1
        qq, _ = divmod(delta - 1, w)
        return qq + 1

    for (delta, sigma, items) in seq:
        if not items:
            tot += wc(delta, sigma)
            continue
        d, s = _pick(S, delta, sigma, Kmax)
        tot += wc(delta - d, sigma * s)
    tot += wc(t_end, eps_end)
    return tot


def br_lmkcdey(inst, f, alpha, beta, w=12):
    seq, e, t = seq_horner(alpha, inst.R.n, inst.gen)
    return run_sequence(inst, f, beta, seq, e, t, {(0, 1)}, w)


def br_traversal(inst, f, alpha, beta, w=12):
    seq, e, t = seq_traversal(alpha, inst.R.n, inst.gen)
    return run_sequence(inst, f, beta, seq, e, t, {(0, 1)}, w)


def br_signed(inst, f, alpha, beta, w=12):
    seq, e, t = seq_traversal(alpha, inst.R.n, inst.gen, merge_signs=True)
    return run_sequence(inst, f, beta, seq, e, t, {(0, 1)}, w)


def br_sparam(inst, f, alpha, beta, K=3, w=12):
    seq, e, t = seq_traversal(alpha, inst.R.n, inst.gen)
    return run_sequence(inst, f, beta, seq, e, t, contiguous_S(K), w)
